# API Documentation

## Core Classes

### Config (`src.utils.config`)

Configuration manager for application settings.

```python
from src.utils.config import Config

config = Config(config_path="config/app_config.yaml")
```

**Properties:**
- `model_path: str` - Model file path
- `model_conf_threshold: float` - Confidence threshold
- `model_iou_threshold: float` - IoU threshold
- `processing_max_frames: int` - Maximum frames to process
- `ui_main_width: int` - Main panel width
- `ui_main_height: int` - Main panel height

**Methods:**
- `get(key_path: str, default: Any) -> Any` - Get config value by path
- `load() -> None` - Load configuration from file

### ObjectDetector (`src.vision.detector`)

YOLO-based object detector with ByteTrack tracking.

```python
from src.vision.detector import ObjectDetector

detector = ObjectDetector(
    model_path="models/yolo11x.pt",
    conf_threshold=0.3,
    iou_threshold=0.5
)
```

**Methods:**
- `detect_and_track(frame: np.ndarray) -> DetectionResult` - Detect and track objects
- `annotate_frame(frame: np.ndarray, result: DetectionResult) -> np.ndarray` - Annotate frame
- `detect_and_annotate(frame: np.ndarray) -> np.ndarray` - Detect, track, and annotate

### VideoProcessor (`src.processing.video_processor`)

Video processing operations.

```python
from src.processing.video_processor import VideoProcessor

processor = VideoProcessor(source_width=500, source_height=300)
```

**Methods:**
- `normalize_frames(frames: List[np.ndarray], rois: List[Tuple], target_height: int) -> List[np.ndarray]` - Normalize frames
- `stack_frames_horizontally(frames: List[np.ndarray]) -> np.ndarray` - Stack frames
- `resize_frame(frame: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray` - Resize frame

### ProcessingWorker (`src.processing.worker_thread`)

Background video processing thread.

```python
from src.processing.worker_thread import ProcessingWorker

worker = ProcessingWorker(
    caps=[cap1, cap2, cap3],
    start_frames=[0, 0, 0],
    rois=[(0, 0, 500, 300), ...],
    output_path="output.mp4",
    output_size=(1500, 300),
    normalize=True,
    stack=True,
    detector=detector
)
```

**Signals:**
- `progress_updated(int, int)` - (current_frame, total_frames)
- `frame_processed(np.ndarray)` - Processed frame
- `finished(str)` - Output path
- `error(str)` - Error message

**Methods:**
- `cancel() -> None` - Cancel processing
- `run() -> None` - Execute processing (called by QThread)

### VideoPlayerApp (`src.ui.main_window`)

Main application window.

```python
from src.ui.main_window import VideoPlayerApp
from src.utils.config import Config

config = Config()
app = VideoPlayerApp(config)
app.show()
```

**Methods:**
- `set_default_parameters() -> None` - Load default ROI parameters
- `process_videos() -> None` - Start video processing
- `closeEvent(event) -> None` - Handle window close

## Utility Functions

### Validators (`src.utils.validators`)

```python
from src.utils.validators import (
    validate_video_path,
    validate_model_path,
    validate_frame_dimensions,
    validate_roi_coordinates
)

# Validate video path
video_path = validate_video_path("video.mp4")  # Returns Path

# Validate model path
model_path = validate_model_path("model.pt")  # Returns Path

# Validate frame
is_valid = validate_frame_dimensions(frame)  # Returns bool

# Validate ROI
is_valid = validate_roi_coordinates(x, y, w, h, max_w, max_h)  # Returns bool
```

### Logger (`src.utils.logger`)

```python
from src.utils.logger import setup_logger

logger = setup_logger(name="my_module", log_level=logging.INFO)
logger.info("Message")
logger.error("Error message", exc_info=True)
```

## Data Structures

### DetectionResult (`src.vision.detector`)

```python
@dataclass
class DetectionResult:
    boxes: List[List[int]]      # [[x1, y1, x2, y2], ...]
    track_ids: List[int]        # Tracking IDs
    confidences: List[float]    # Confidence scores
    classes: List[str]          # Class names
```

## Exceptions

### Custom Exceptions (`src.utils.exceptions`)

```python
from src.utils.exceptions import (
    VideoLoadError,
    ModelLoadError,
    ProcessingError,
    ConfigError,
    ValidationError
)

try:
    validate_video_path("invalid.mp4")
except VideoLoadError as e:
    print(f"Video error: {e}")
```

## Usage Examples

### Basic Detection

```python
import cv2
from src.vision.detector import ObjectDetector

detector = ObjectDetector("models/yolo11x.pt")
frame = cv2.imread("image.jpg")
annotated = detector.detect_and_annotate(frame)
cv2.imwrite("output.jpg", annotated)
```

### Video Processing

```python
from src.processing.video_processor import VideoProcessor

processor = VideoProcessor(500, 300)
frames = [frame1, frame2, frame3]
rois = [(0, 0, 500, 300), (0, 0, 500, 300), (0, 0, 500, 300)]
normalized = processor.normalize_frames(frames, rois, 300)
stacked = processor.stack_frames_horizontally(normalized)
```

### Custom Configuration

```python
from src.utils.config import Config

# Load custom config
config = Config("config/custom_config.yaml")

# Access values
model_path = config.model_path
max_frames = config.processing_max_frames
```

## Thread Safety

- UI operations must be performed on the main thread
- Video processing runs in worker thread
- Use Qt signals/slots for thread communication
- Don't access Qt widgets from worker thread directly

## Best Practices

1. Always validate inputs using validators
2. Handle exceptions appropriately
3. Use logging for debugging
4. Release video captures when done
5. Use type hints for better code clarity
6. Follow the existing code style

