"""Background video processing worker thread."""

from typing import List, Optional, Tuple
import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from ..utils.exceptions import ProcessingError
from ..utils.logger import setup_logger
from .frame_processor import FrameProcessor
from .video_processor import VideoProcessor

logger = setup_logger()


class ProcessingWorker(QThread):
    """Background worker for video processing."""
    
    # Signals
    progress_updated = pyqtSignal(int, int)  # current_frame, total_frames
    frame_processed = pyqtSignal(np.ndarray)  # processed frame
    finished = pyqtSignal(str)  # output path
    error = pyqtSignal(str)  # error message
    
    def __init__(
        self,
        caps: List[cv2.VideoCapture],
        start_frames: List[int],
        rois: List[Tuple[int, int, int, int]],
        output_path: str,
        output_size: Tuple[int, int],
        normalize: bool = False,
        stack: bool = False,
        detector=None,
        max_frames: int = 3000,
        source_width: int = 500,
        source_height: int = 300
    ):
        """
        Initialize processing worker.
        
        Args:
            caps: List of VideoCapture objects
            start_frames: List of starting frame numbers
            rois: List of ROI tuples (x, y, width, height)
            output_path: Output video path
            output_size: Output video size (width, height)
            normalize: Whether to normalize frames
            stack: Whether to stack frames horizontally
            detector: ObjectDetector instance (optional)
            max_frames: Maximum frames to process
            source_width: Source video width
            source_height: Source video height
        """
        super().__init__()
        self.caps = caps
        self.start_frames = start_frames
        self.rois = rois
        self.output_path = output_path
        self.output_size = output_size
        self.normalize = normalize
        self.stack = stack
        self.detector = detector
        self.max_frames = max_frames
        self.source_width = source_width
        self.source_height = source_height
        
        self._is_cancelled = False
        self.frame_processor = FrameProcessor()
        self.video_processor = VideoProcessor(source_width, source_height)
    
    def cancel(self) -> None:
        """Cancel processing."""
        self._is_cancelled = True
        logger.info("Processing cancelled by user")
    
    def run(self) -> None:
        """Execute video processing."""
        try:
            logger.info(f"Starting video processing: {self.output_path}")
            
            # Set starting frames
            for cap, start_frame in zip(self.caps, self.start_frames):
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            
            # Calculate total frames
            min_frame_count = float('inf')
            for cap, start_frame in zip(self.caps, self.start_frames):
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                available = total - start_frame
                if available > 0:
                    min_frame_count = min(min_frame_count, available)
            
            if min_frame_count == float('inf') or min_frame_count <= 0:
                raise ProcessingError("Invalid frame count")
            
            total_frames = min(min_frame_count, self.max_frames)
            
            # Create video writer
            writer = self.frame_processor.create_video_writer(
                self.output_path,
                self.output_size
            )
            
            frame_count = 0
            
            try:
                for frame_idx in range(total_frames):
                    if self._is_cancelled:
                        logger.info("Processing cancelled")
                        break
                    
                    # Read frames from all cameras
                    frames = self.frame_processor.read_frames_sync(self.caps)
                    if not frames:
                        logger.warning(f"Failed to read frames at index {frame_idx}")
                        break
                    
                    # Process frames
                    processed_frame = self._process_frames(frames)
                    
                    if processed_frame is not None:
                        # Write frame
                        self.frame_processor.write_frame(
                            writer,
                            processed_frame,
                            self.output_size
                        )
                        
                        # Emit signals
                        self.frame_processed.emit(processed_frame)
                        self.progress_updated.emit(frame_count + 1, total_frames)
                        
                        frame_count += 1
                
                writer.release()
                
                if frame_count > 0:
                    logger.info(f"Processing completed: {frame_count} frames")
                    self.finished.emit(self.output_path)
                else:
                    raise ProcessingError("No frames processed")
            
            except Exception as e:
                writer.release()
                raise ProcessingError(f"Frame processing error: {e}") from e
        
        except Exception as e:
            error_msg = f"Processing failed: {str(e)}"
            logger.error(error_msg, exc_info=True)
            self.error.emit(error_msg)
    
    def _process_frames(self, frames: List[np.ndarray]) -> Optional[np.ndarray]:
        """
        Process frames through pipeline.
        
        Args:
            frames: Input frames
            
        Returns:
            Processed frame or None
        """
        try:
            processed = frames.copy()
            
            # Normalize if requested
            if self.normalize:
                processed = self.video_processor.normalize_frames(
                    processed,
                    self.rois,
                    self.output_size[1]  # target height
                )
            
            # Stack if requested
            if self.stack:
                if len(processed) > 1:
                    result_frame = self.video_processor.stack_frames_horizontally(processed)
                else:
                    result_frame = processed[0]
            else:
                result_frame = processed[0]
            
            # Apply detection if detector is provided
            if self.detector:
                result_frame = self.detector.detect_and_annotate(result_frame)
            
            return result_frame
        
        except Exception as e:
            logger.error(f"Frame processing error: {e}", exc_info=True)
            return None

