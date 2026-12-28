"""YOLO object detector with ByteTrack tracking and cross-camera hand-off."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes
from ..utils.exceptions import ConfigError, ModelLoadError, ProcessingError
from ..utils.logger import setup_logger
from ..utils.validators import validate_model_path, validate_frame_dimensions
from .annotator import FrameAnnotator
from .handoff import HandoffRoute, SeamHandoff
from .reid import VehicleEmbedder
from .tracker import VehicleTracker, get_tracker_config_path

logger = setup_logger()

# Names used in the configuration that differ from the names in the model
CLASS_ALIASES = {'motorbike': 'motorcycle'}

# A detection is a known false object if its box covers the same area (IoU). A
# vehicle in front of the object has a clearly different box and is kept.
FALSE_OBJECT_IOU = 0.6


class _BoxNetwork(torch.nn.Module):
    """YOLO network reduced to its prediction tensor, which makes it traceable."""

    def __init__(self, network: torch.nn.Module):
        super().__init__()
        self.network = network

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)[0]


@dataclass
class DetectionResult:
    """Detection result data structure."""
    boxes: List[List[int]]  # [[x1, y1, x2, y2], ...]
    track_ids: List[int]    # 0 = vehicle still being identified after crossing a seam
    confidences: List[float]
    classes: List[str]


class ObjectDetector:
    """YOLO-based vehicle detector with identity tracking over all camera views."""

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.1,
        iou_threshold: float = 0.5,
        tracker_config_path: str = "config/bytetrack.yaml",
        classes: Optional[List[str]] = None,
        image_size: int = 1216,
        reid_model_path: Optional[str] = None
    ):
        """
        Initialize object detector.

        Args:
            model_path: Path to YOLO model file
            conf_threshold: Lowest confidence passed to the tracker. Keep it at
                or below track_low_thresh, otherwise ByteTrack's second
                association stage receives nothing.
            iou_threshold: IoU threshold
            tracker_config_path: Path to tracker config
            classes: List of class names to detect (None for all)
            image_size: Network input width. Keep it close to the composite width,
                a smaller value shrinks distant vehicles until they are missed.
            reid_model_path: Path to the vehicle re-ID model (None = no hand-off)

        Raises:
            ModelLoadError: If a model cannot be loaded
            ConfigError: If a class name or the tracker config is invalid
        """
        self.model_path = validate_model_path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.image_size = image_size
        self.tracker_config_path = get_tracker_config_path(tracker_config_path)
        self.annotator = FrameAnnotator()
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

        try:
            self.model = YOLO(str(self.model_path))
            self.class_names = self.model.names
            network = self.model.model.fuse(verbose=False).eval().to(self.device)
            self.network = _BoxNetwork(network)
            self.letterbox = LetterBox((image_size, image_size), auto=True, stride=int(network.stride.max()))
            self._traced: Dict[torch.Size, torch.nn.Module] = {}
        except Exception as e:
            raise ModelLoadError(f"Failed to load YOLO model: {e}") from e

        self.class_ids = self._resolve_classes(classes or [])
        self.embedder = VehicleEmbedder(reid_model_path) if reid_model_path else None

        if self.device == 'cpu':
            logger.warning(
                "CUDA is not available: detection runs on the CPU and will be far below "
                "30 FPS. Install the CUDA build of PyTorch (see README)."
            )
        else:
            logger.info(f"YOLO runs on {torch.cuda.get_device_name(0)}")
        self.start_run()

    def _resolve_classes(self, names: List[str]) -> Optional[List[int]]:
        """Translate class names to the class indexes of the model."""
        if not names:
            return None
        index = {name: i for i, name in self.class_names.items()}
        wanted = [CLASS_ALIASES.get(name, name) for name in names]
        unknown = [name for name in wanted if name not in index]
        if unknown:
            raise ConfigError(f"Classes not known by the model: {', '.join(unknown)}")
        return [index[name] for name in wanted]

    def start_run(
        self,
        frame_rate: int = 30,
        seams: Sequence[int] = (),
        frame_size: Tuple[int, int] = (0, 0),
        routes: Sequence[HandoffRoute] = (),
        false_objects: Sequence[Sequence[float]] = ()
    ) -> None:
        """
        Forget all identities and prepare for a new video.

        Args:
            frame_rate: Rate of the frames passed to track()
            seams: X positions of the boundaries between views in the composite
            frame_size: Composite (width, height)
            routes: Hand-off routes between the views. Without routes ByteTrack
                treats the composite as one single view.
            false_objects: Boxes (x1, y1, x2, y2) in the composite of things that
                the network mistakes for vehicles, e.g. a shop front
        """
        self.false_objects = np.array(false_objects, dtype=np.float32).reshape(-1, 4)
        self.handoff: Optional[SeamHandoff] = None
        if routes and seams and self.embedder is not None:
            self.handoff = SeamHandoff(routes, seams, frame_size, self.embedder)
        self.tracker = VehicleTracker(
            self.tracker_config_path, seams if self.handoff else (), frame_rate
        )

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """
        Detect vehicles in a frame.

        Args:
            frame: Input BGR frame

        Returns:
            Array (N, 6) of x1, y1, x2, y2, confidence, class

        Raises:
            ProcessingError: If detection fails
        """
        validate_frame_dimensions(frame)
        try:
            return self._drop_false_objects(self._predict(frame))
        except Exception as e:
            raise ProcessingError(f"Detection failed: {e}") from e

    def _drop_false_objects(self, detections: np.ndarray) -> np.ndarray:
        """Remove the detections of known things that are not vehicles."""
        if len(detections) == 0 or len(self.false_objects) == 0:
            return detections
        boxes, known = detections[:, None, :4], self.false_objects[None]
        overlap = np.minimum(boxes[..., 2:], known[..., 2:]) - np.maximum(boxes[..., :2], known[..., :2])
        shared = np.maximum(overlap, 0).prod(axis=2)
        areas = [(b[..., 2:] - b[..., :2]).prod(axis=2) for b in (boxes, known)]
        iou = shared / np.maximum(areas[0] + areas[1] - shared, 1e-6)
        return detections[iou.max(axis=1) < FALSE_OBJECT_IOU]

    @torch.inference_mode()
    def _predict(self, frame: np.ndarray) -> np.ndarray:
        """
        Do what YOLO.predict() does, with a traced network.

        The original network consists of hundreds of Python calls that compete
        with the other threads for the interpreter. Traced, it is a single call.
        """
        image = self.letterbox(image=frame)[..., ::-1].transpose(2, 0, 1)  # BGR to RGB, channels first
        images = torch.from_numpy(np.ascontiguousarray(image)).to(self.device).float()[None] / 255
        if images.shape not in self._traced:
            self._traced[images.shape] = torch.jit.trace(self.network, images, check_trace=False)
        boxes = non_max_suppression(
            self._traced[images.shape](images),
            self.conf_threshold,
            self.iou_threshold,
            classes=self.class_ids,
            agnostic=True  # one box per vehicle, even if "car" and "truck" both fit
        )[0]
        boxes[:, :4] = scale_boxes(images.shape[2:], boxes[:, :4], frame.shape)
        return boxes.cpu().numpy()

    def identify(
        self,
        detections: np.ndarray,
        sources: Optional[Sequence[np.ndarray]] = None
    ) -> DetectionResult:
        """
        Assign identities to the detections of the next frame.

        Args:
            detections: Output of detect()
            sources: Each view in its original resolution (needed for hand-off)

        Returns:
            DetectionResult with boxes, IDs, confidences and classes
        """
        try:
            tracks = self.tracker.update(detections)
            if self.handoff is not None and sources is not None:
                ids = self.handoff.update(tracks, sources)
            else:
                ids = tracks[:, 4].astype(int).tolist()
            return DetectionResult(
                boxes=tracks[:, :4].astype(int).tolist(),
                track_ids=ids,
                confidences=tracks[:, 5].tolist(),
                classes=[self.class_names[int(c)] for c in tracks[:, 6]]
            )
        except Exception as e:
            raise ProcessingError(f"Tracking failed: {e}") from e

    def annotate_frame(self, frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        """
        Annotate frame with detection results.

        Args:
            frame: Input frame
            result: DetectionResult

        Returns:
            Annotated copy of the frame
        """
        annotated = frame.copy()
        for (x1, y1, x2, y2), track_id in zip(result.boxes, result.track_ids):
            if x2 > x1 and y2 > y1:
                self.annotator.draw_detection(annotated, x1, y1, x2, y2, track_id)
        return annotated
