"""YOLO object detector and tracker."""

from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import torch
from ultralytics import YOLO
from ..utils.exceptions import ModelLoadError, ProcessingError
from ..utils.validators import validate_model_path, validate_frame_dimensions
from .tracker import get_tracker_config_path
from .annotator import FrameAnnotator


@dataclass
class DetectionResult:
    """Detection result data structure."""
    boxes: List[List[int]]  # [[x1, y1, x2, y2], ...]
    track_ids: List[int]
    confidences: List[float]
    classes: List[str]


class ObjectDetector:
    """YOLO-based object detector with ByteTrack tracking."""
    
    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.3,
        iou_threshold: float = 0.5,
        tracker_config_path: str = "config/bytetrack.yaml",
        classes: Optional[List[str]] = None
    ):
        """
        Initialize object detector.
        
        Args:
            model_path: Path to YOLO model file
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold
            tracker_config_path: Path to tracker config
            classes: List of class names to detect (None for all)
            
        Raises:
            ModelLoadError: If model cannot be loaded
        """
        self.model_path = validate_model_path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.classes = classes or []
        
        try:
            self.model = YOLO(str(self.model_path))
            self._check_gpu()
        except Exception as e:
            raise ModelLoadError(f"Failed to load YOLO model: {e}") from e
        
        self.tracker_config_path = get_tracker_config_path(tracker_config_path)
        self.annotator = FrameAnnotator()
        
        # COCO class names
        self.class_names = [
            "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
            "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
            "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
            "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
            "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
            "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
            "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse",
            "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
            "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
        ]
    
    def _check_gpu(self) -> None:
        """Check GPU availability and log status."""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"YOLO model loaded on device: {device}")
    
    def detect_and_track(self, frame: np.ndarray) -> DetectionResult:
        """
        Detect objects and track them in frame.
        
        Args:
            frame: Input BGR frame
            
        Returns:
            DetectionResult with boxes, track IDs, confidences, and classes
            
        Raises:
            ProcessingError: If detection fails
        """
        validate_frame_dimensions(frame)
        
        try:
            results = self.model.track(
                frame,
                persist=True,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                tracker=self.tracker_config_path
            )
            
            boxes = []
            track_ids = []
            confidences = []
            classes = []
            
            if results and hasattr(results[0], 'boxes'):
                for box in results[0].boxes:
                    try:
                        x1, y1, x2, y2 = (int(coord) for coord in box.xyxy[0])
                        w, h = x2 - x1, y2 - y1
                        
                        if w <= 0 or h <= 0:
                            continue
                        
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        class_name = self.class_names[cls]
                        
                        # Filter by class if specified
                        if self.classes and class_name not in self.classes:
                            continue
                        
                        if conf > self.conf_threshold:
                            boxes.append([x1, y1, x2, y2])
                            confidences.append(conf)
                            classes.append(class_name)
                            
                            if hasattr(box, 'id') and box.id is not None:
                                track_ids.append(int(box.id[0]))
                            else:
                                track_ids.append(-1)
                    
                    except Exception as e:
                        print(f"Error processing detection box: {e}")
                        continue
            
            return DetectionResult(boxes, track_ids, confidences, classes)
        
        except Exception as e:
            raise ProcessingError(f"Detection failed: {e}") from e
    
    def annotate_frame(self, frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        """
        Annotate frame with detection results.
        
        Args:
            frame: Input frame
            result: DetectionResult
            
        Returns:
            Annotated frame
        """
        frame_copy = frame.copy()
        
        for i, (box, track_id) in enumerate(zip(result.boxes, result.track_ids)):
            if track_id < 0:
                continue
            
            x1, y1, x2, y2 = box
            self.annotator.draw_detection(frame_copy, x1, y1, x2, y2, track_id)
        
        return frame_copy
    
    def detect_and_annotate(self, frame: np.ndarray) -> np.ndarray:
        """
        Detect, track, and annotate frame in one call.
        
        Args:
            frame: Input BGR frame
            
        Returns:
            Annotated frame
        """
        result = self.detect_and_track(frame)
        return self.annotate_frame(frame, result)

