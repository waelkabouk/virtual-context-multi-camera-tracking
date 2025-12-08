"""Worker thread for loading video files asynchronously."""

import cv2
from PyQt5.QtCore import QThread, pyqtSignal
from ...utils.validators import validate_video_path
from ...utils.constants import DEFAULT_FPS
from ...utils.logger import setup_logger

logger = setup_logger()


class VideoLoaderWorker(QThread):
    """Background worker for loading video files."""
    
    # Signals
    video_loaded = pyqtSignal(object, int, float, str)  # VideoCapture, total_frames, fps, file_path
    error = pyqtSignal(str)  # error message
    
    def __init__(self, file_path: str):
        """
        Initialize video loader worker.
        
        Args:
            file_path: Path to video file
        """
        super().__init__()
        self.file_path = file_path
    
    def run(self) -> None:
        """Load video in background thread."""
        try:
            validate_video_path(self.file_path)
            cap = cv2.VideoCapture(self.file_path)
            
            if not cap.isOpened():
                error_msg = f"Failed to open video: {self.file_path}"
                logger.error(error_msg)
                self.error.emit(error_msg)
                return
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
            
            logger.info(f"Video loaded: {self.file_path}")
            self.video_loaded.emit(cap, total_frames, fps, self.file_path)
        
        except Exception as e:
            error_msg = f"Error opening video: {e}"
            logger.error(error_msg, exc_info=True)
            self.error.emit(error_msg)

