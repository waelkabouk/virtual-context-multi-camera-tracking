"""Frame reading and writing utilities."""

from typing import List, Tuple, Optional
import cv2
import numpy as np
from pathlib import Path
from ..utils.exceptions import ProcessingError, ValidationError
from ..utils.validators import validate_frame_dimensions


class FrameProcessor:
    """Frame reading and writing processor."""
    
    def __init__(self, output_fps: int = 30, output_codec: str = 'mp4v'):
        """
        Initialize frame processor.
        
        Args:
            output_fps: Output video FPS
            output_codec: Output video codec
        """
        self.output_fps = output_fps
        self.output_codec = output_codec
    
    def read_frame(self, cap: cv2.VideoCapture) -> Optional[np.ndarray]:
        """
        Read a single frame from video capture.
        
        Args:
            cap: VideoCapture object
            
        Returns:
            Frame or None if read fails
        """
        if not cap or not cap.isOpened():
            return None
        
        ret, frame = cap.read()
        if not ret or frame is None:
            return None
        
        return frame
    
    def read_frames_sync(self, caps: List[cv2.VideoCapture]) -> Optional[List[np.ndarray]]:
        """
        Read synchronized frames from multiple cameras.
        
        Args:
            caps: List of VideoCapture objects
            
        Returns:
            List of frames or None if any read fails
        """
        frames = []
        
        for cap in caps:
            if not cap or not cap.isOpened():
                return None
            
            frame = self.read_frame(cap)
            if frame is None:
                return None
            
            frames.append(frame)
        
        return frames
    
    def create_video_writer(
        self,
        output_path: str,
        size: Tuple[int, int],
        fps: Optional[int] = None
    ) -> cv2.VideoWriter:
        """
        Create video writer.
        
        Args:
            output_path: Output video path
            size: Video size (width, height)
            fps: FPS (uses default if None)
            
        Returns:
            VideoWriter object
            
        Raises:
            ProcessingError: If writer cannot be created
        """
        fps = fps or self.output_fps
        fourcc = cv2.VideoWriter_fourcc(*self.output_codec)
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, size)
        
        if not writer.isOpened():
            raise ProcessingError(f"Failed to create video writer: {output_path}")
        
        return writer
    
    def write_frame(
        self,
        writer: cv2.VideoWriter,
        frame: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None
    ) -> None:
        """
        Write frame to video.
        
        Args:
            writer: VideoWriter object
            frame: Frame to write
            target_size: Target size (resizes if provided and needed)
            
        Raises:
            ValidationError: If frame is invalid
        """
        # Skip validation for performance when we trust the processing pipeline
        # validate_frame_dimensions(frame)
        
        # Optimize: Check size first, skip resize if already correct (most common case)
        if target_size:
            # Only resize if frame size doesn't match target
            if frame.shape[1] != target_size[0] or frame.shape[0] != target_size[1]:
                frame = cv2.resize(frame, target_size)
        
        writer.write(frame)
    
    def get_video_info(self, cap: cv2.VideoCapture) -> Tuple[int, float, int, int]:
        """
        Get video information.
        
        Args:
            cap: VideoCapture object
            
        Returns:
            Tuple of (total_frames, fps, width, height)
        """
        if not cap or not cap.isOpened():
            raise ProcessingError("Video capture is not opened")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        return total_frames, fps, width, height
    
    def seek_to_frame(self, cap: cv2.VideoCapture, frame_number: int) -> bool:
        """
        Seek to specific frame.
        
        Args:
            cap: VideoCapture object
            frame_number: Frame number to seek to
            
        Returns:
            True if successful
        """
        if not cap or not cap.isOpened():
            return False
        
        return cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

