"""Worker thread for loading YOLO detector asynchronously."""

from typing import Optional
from PyQt5.QtCore import QThread, pyqtSignal
from ...vision.detector import ObjectDetector
from ...utils.logger import setup_logger

logger = setup_logger()


class DetectorLoaderWorker(QThread):
    """Background worker for loading YOLO detector."""
    
    # Signals
    detector_loaded = pyqtSignal(object)  # ObjectDetector
    error = pyqtSignal(str)  # error message
    
    def __init__(
        self,
        model_path: str,
        conf_threshold: float,
        iou_threshold: float,
        tracker_config_path: str,
        classes: Optional[list],
        image_size: int = 1216,
        reid_model_path: Optional[str] = None
    ):
        """
        Initialize detector loader worker.
        
        Args:
            model_path: Path to YOLO model file
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold
            tracker_config_path: Path to tracker config
            classes: List of class names to detect (None for all)
            image_size: Network input width
            reid_model_path: Path to the vehicle re-ID model (None = no hand-off)
        """
        super().__init__()
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.tracker_config_path = tracker_config_path
        self.classes = classes
        self.image_size = image_size
        self.reid_model_path = reid_model_path
    
    def run(self) -> None:
        """Load detector in background thread."""
        try:
            detector = ObjectDetector(
                model_path=self.model_path,
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold,
                tracker_config_path=self.tracker_config_path,
                classes=self.classes,
                image_size=self.image_size,
                reid_model_path=self.reid_model_path
            )
            logger.info("YOLO detector loaded successfully")
            self.detector_loaded.emit(detector)
        except Exception as e:
            error_msg = f"Failed to load detector: {e}"
            logger.error(error_msg, exc_info=True)
            self.error.emit(error_msg)

