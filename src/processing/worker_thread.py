"""Background video processing worker thread."""

from typing import List, Optional, Tuple
import cv2
import numpy as np
import queue
import threading
import time
from PyQt5.QtCore import QThread, pyqtSignal
from ..utils.exceptions import ProcessingError
from ..utils.logger import setup_logger
from .frame_processor import FrameProcessor
from .video_processor import VideoProcessor

logger = setup_logger()

# Maximum UI update rate (FPS) - will be set adaptively based on detected FPS
# Cap at 60 FPS to prevent UI overload
MAX_UI_FPS_CAP = 60

# Frame skipping for detection (process every Nth frame)
DETECTION_SKIP_INTERVAL = 2  # Process detection every 10th frame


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
        source_height: int = 300,
        output_fps: Optional[int] = None,
        output_codec: str = 'mp4v'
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
            output_fps: Output video FPS (None = use default from config)
            output_codec: Output video codec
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
        # Use provided output_fps or default to 30
        fps = output_fps if output_fps is not None else 30
        self.frame_processor = FrameProcessor(output_fps=fps, output_codec=output_codec)
        self.video_processor = VideoProcessor(source_width, source_height)
        
        # Adaptive UI update throttling based on detected FPS
        # Cap at MAX_UI_FPS_CAP to prevent UI overload, but allow lower FPS for slower videos
        self.max_ui_fps = min(fps, MAX_UI_FPS_CAP) if fps > 0 else 30
        self.min_ui_update_interval = 1.0 / self.max_ui_fps
        
        # Queues for parallel I/O processing
        self.input_queue = queue.Queue(maxsize=15)  # Raw frames from reader
        self.output_queue = queue.Queue(maxsize=15)  # Processed frames for writer
        
        # UI update throttling
        self._last_ui_update_time = 0.0
        
        # Frame skipping for detection
        self._frame_counter = 0
    
    def cancel(self) -> None:
        """Cancel processing."""
        self._is_cancelled = True
        # Signal threads to stop by putting sentinel values
        try:
            # Clear queues and signal stop
            while not self.input_queue.empty():
                try:
                    self.input_queue.get_nowait()
                except queue.Empty:
                    break
            self.input_queue.put(None)
            
            while not self.output_queue.empty():
                try:
                    self.output_queue.get_nowait()
                except queue.Empty:
                    break
            self.output_queue.put(None)
        except Exception:
            pass  # Ignore errors during cleanup
        logger.info("Processing cancelled by user")
    
    def _reader_thread(self, total_frames: int) -> None:
        """
        Reader thread that pre-reads frames from all cameras.
        
        Args:
            total_frames: Total number of frames to read
        """
        try:
            for frame_idx in range(total_frames):
                if self._is_cancelled:
                    break
                
                # Read frames from all cameras
                frames = self.frame_processor.read_frames_sync(self.caps)
                if not frames:
                    logger.warning(f"Failed to read frames at index {frame_idx}")
                    self.input_queue.put(None)  # Signal end of reading
                    break
                
                # Put frames in queue (blocking if queue is full)
                self.input_queue.put((frame_idx, frames))
            
            # Signal end of reading
            self.input_queue.put(None)
            logger.debug("Reader thread finished")
        
        except Exception as e:
            logger.error(f"Reader thread error: {e}", exc_info=True)
            self.input_queue.put(None)  # Signal error/end
    
    def _writer_thread(self, writer: cv2.VideoWriter, total_frames: int) -> int:
        """
        Writer thread that writes processed frames to video.
        
        Args:
            writer: VideoWriter object
            total_frames: Total number of frames expected
            
        Returns:
            Number of frames written
        """
        frame_count = 0
        try:
            while frame_count < total_frames:
                if self._is_cancelled:
                    break
                
                try:
                    # Get processed frame from queue with timeout for cancellation checks
                    item = self.output_queue.get(timeout=1.0)
                    
                    if item is None:  # Sentinel value - end of processing
                        break
                    
                    frame_idx, processed_frame = item
                    
                    if processed_frame is not None:
                        # Write frame (optimized write_frame skips resize if already correct size)
                        self.frame_processor.write_frame(
                            writer,
                            processed_frame,
                            self.output_size
                        )
                        frame_count += 1
                
                except queue.Empty:
                    # Timeout - check cancellation and continue
                    continue
                except Exception as e:
                    logger.error(f"Writer thread error writing frame: {e}", exc_info=True)
                    break
            
            logger.debug(f"Writer thread finished: {frame_count} frames written")
            return frame_count
        
        except Exception as e:
            logger.error(f"Writer thread error: {e}", exc_info=True)
            return frame_count
    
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
            
            # Start reader and writer threads
            reader_thread = threading.Thread(
                target=self._reader_thread,
                args=(total_frames,),
                daemon=True
            )
            writer_thread = threading.Thread(
                target=self._writer_thread,
                args=(writer, total_frames),
                daemon=True
            )
            
            reader_thread.start()
            writer_thread.start()
            
            frame_count = 0
            self._frame_counter = 0  # Reset frame counter for detection skipping
            
            # Detect if frame skipping is active
            # Frame skipping is active when detector is provided and skip interval > 1
            _frame_skipping_active = (
                self.detector is not None and 
                DETECTION_SKIP_INTERVAL > 1
            )
            
            try:
                # Main processing loop: consume from input_queue, process, put in output_queue
                while frame_count < total_frames:
                    if self._is_cancelled:
                        logger.info("Processing cancelled")
                        break
                    
                    try:
                        # Get frames from input queue with timeout for cancellation checks
                        item = self.input_queue.get(timeout=1.0)
                        
                        if item is None:  # Sentinel value - end of reading
                            break
                        
                        frame_idx, frames = item
                        
                        # Process frames
                        processed_frame = self._process_frames(frames)
                        
                        if processed_frame is not None:
                            # Put processed frame in output queue
                            self.output_queue.put((frame_idx, processed_frame))
                            
                            # Conditionally throttle UI updates based on frame skipping status
                            if _frame_skipping_active:
                                # Frame skipping active: emit every frame without throttling
                                # (frames are processed fast, so no need to throttle)
                                self.frame_processed.emit(processed_frame)
                            else:
                                # No frame skipping: apply adaptive time-based throttling
                                # Throttle to detected FPS (capped at MAX_UI_FPS_CAP)
                                current_time = time.time()
                                if current_time - self._last_ui_update_time >= self.min_ui_update_interval:
                                    self.frame_processed.emit(processed_frame)
                                    self._last_ui_update_time = current_time
                            
                            # Emit progress update (less frequent, already efficient)
                            self.progress_updated.emit(frame_count + 1, total_frames)
                            
                            frame_count += 1
                    
                    except queue.Empty:
                        # Timeout - check cancellation and continue
                        continue
                    except Exception as e:
                        logger.error(f"Processing error: {e}", exc_info=True)
                        break
                
                # Signal end of processing to writer thread
                self.output_queue.put(None)
                
                # Wait for threads to finish
                reader_thread.join(timeout=5.0)
                writer_thread.join(timeout=10.0)
                
                writer.release()
                
                if frame_count > 0:
                    logger.info(f"Processing completed: {frame_count} frames")
                    self.finished.emit(self.output_path)
                else:
                    raise ProcessingError("No frames processed")
            
            except Exception as e:
                # Signal threads to stop
                self.input_queue.put(None)
                self.output_queue.put(None)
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
            
            # Apply detection if detector is provided (with frame skipping)
            if self.detector:
                # Only run detection every Nth frame to improve performance
                if self._frame_counter % DETECTION_SKIP_INTERVAL == 0:
                    result_frame = self.detector.detect_and_annotate(result_frame)
                # For skipped frames, return frame without annotations
                # (frame is still processed and written, just without detection boxes)
            
            # Increment frame counter for next frame
            self._frame_counter += 1
            
            return result_frame
        
        except Exception as e:
            logger.error(f"Frame processing error: {e}", exc_info=True)
            return None

