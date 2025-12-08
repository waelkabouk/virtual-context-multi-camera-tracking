"""Worker thread for loading processed result video asynchronously."""

import os
import cv2
from PyQt5.QtCore import QThread, pyqtSignal
from ...utils.logger import setup_logger

logger = setup_logger()


class ResultLoaderWorker(QThread):
    """Background worker for loading processed result video."""
    
    # Signals
    result_loaded = pyqtSignal(object, int, float)  # VideoCapture, total_frames, fps
    error = pyqtSignal(str)  # error message
    
    def __init__(self, output_path: str, detected_fps: int):
        """
        Initialize result loader worker.
        
        Args:
            output_path: Path to processed video file
            detected_fps: Detected FPS from input video
        """
        super().__init__()
        self.output_path = output_path
        self.detected_fps = detected_fps
    
    def run(self) -> None:
        """Load result video in background thread."""
        try:
            if not os.path.exists(self.output_path) or os.path.getsize(self.output_path) == 0:
                error_msg = "Result video file is empty or missing"
                logger.error(error_msg)
                self.error.emit(error_msg)
                return
            
            cap = cv2.VideoCapture(self.output_path)
            if not cap.isOpened():
                error_msg = f"Failed to open result video: {self.output_path}"
                logger.error(error_msg)
                self.error.emit(error_msg)
                return
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            # Use detected FPS instead of reading from output video
            fps = self.detected_fps if self.detected_fps else 30
            
            logger.info(f"Result video loaded: {self.output_path}")
            self.result_loaded.emit(cap, total_frames, fps)
        
        except Exception as e:
            error_msg = f"Error loading result: {e}"
            logger.error(error_msg, exc_info=True)
            self.error.emit(error_msg)

