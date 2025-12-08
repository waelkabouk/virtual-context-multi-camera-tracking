# Configuration Reference

## Configuration Files

The application uses YAML-based configuration files located in the `config/` directory.

## Main Configuration (`config/app_config.yaml`)

### Model Section

```yaml
model:
  path: "models/yolo11x.pt"           # Path to YOLO model file
  conf_threshold: 0.3                 # Confidence threshold (0.0-1.0)
  iou_threshold: 0.5                   # IoU threshold for NMS (0.0-1.0)
  tracker_config: "config/bytetrack.yaml"  # Tracker configuration file
  classes: ["car", "truck", "bus", "motorbike"]  # Classes to detect
```

**Parameters:**
- `path`: Relative or absolute path to YOLO model (.pt file)
- `conf_threshold`: Minimum confidence for detections (lower = more detections)
- `iou_threshold`: Intersection over Union threshold for non-maximum suppression
- `tracker_config`: Path to ByteTrack configuration
- `classes`: List of COCO class names to filter detections

### Processing Section

```yaml
processing:
  max_frames: 3000                      # Maximum frames to process
  output_fps: 30                        # Output video FPS
  output_codec: "mp4v"                  # Output video codec
  output_dir: "data/output"             # Output directory
  output_filename: "result_video.mp4"   # Output filename
```

**Parameters:**
- `max_frames`: Limit on frames processed (prevents memory issues)
- `output_fps`: Frame rate of output video
- `output_codec`: OpenCV fourcc codec (e.g., "mp4v", "XVID", "H264")
- `output_dir`: Directory for output videos
- `output_filename`: Name of output video file

### UI Section

```yaml
ui:
  main_width: 1500                      # Main result width (pixels)
  main_height: 300                       # Main height (pixels)
  window_size: [1800, 800]              # Window size [width, height]
  num_cameras: 3                         # Number of camera panels
```

**Parameters:**
- `main_width`: Width of the result video panel
- `main_height`: Height of video panels
- `window_size`: Application window size
- `num_cameras`: Number of source video panels (typically 3)

### Video Section

```yaml
video:
  supported_formats: [".mp4", ".avi", ".mkv"]  # Supported video formats
```

**Parameters:**
- `supported_formats`: List of supported video file extensions

## ROI Presets (`config/roi_presets.yaml`)

```yaml
presets:
  default:
    - roi: [0, 0, 500, 300]              # [x, y, width, height]
      start_time: "00:00.500"            # Start time (mm:ss.sss)
    - roi: [107, 0, 345, 297]
      start_time: "00:02.000"
    - roi: [111, 0, 389, 291]
      start_time: "00:03.300"
```

**Format:**
- `roi`: List of [x, y, width, height] coordinates
- `start_time`: Timestamp in "mm:ss.sss" format

## ByteTrack Configuration (`config/bytetrack.yaml`)

```yaml
tracker_type: 'bytetrack'

track_high_thresh: 0.3      # High confidence threshold
track_low_thresh: 0.2      # Low confidence threshold
new_track_thresh: 0.68     # Threshold for new track creation
track_buffer: 100          # Track buffer size (frames)
match_thresh: 0.9          # Matching threshold
fuse_score: True           # Fuse detection score
min_box_area: 10           # Minimum bounding box area
frame_rate: 30             # Video frame rate
```

**Parameters:**
- `track_high_thresh`: High confidence detections are tracked immediately
- `track_low_thresh`: Low confidence detections are tracked with delay
- `new_track_thresh`: Confidence threshold for creating new tracks
- `track_buffer`: Number of frames to keep track history
- `match_thresh`: IoU threshold for track matching
- `fuse_score`: Whether to fuse detection score with track score
- `min_box_area`: Minimum area to consider valid detection
- `frame_rate`: Video frame rate (affects track prediction)

## Environment Variables

The application can be configured via environment variables (future feature):

- `CONFIG_PATH`: Override default config path
- `LOG_LEVEL`: Set logging level (DEBUG, INFO, WARNING, ERROR)
- `MODEL_PATH`: Override model path

## Configuration Validation

The application validates configuration on startup:

- Required sections must exist
- File paths must be valid
- Numeric values must be in valid ranges
- Lists must contain valid values

## Configuration Examples

### High Precision Detection

```yaml
model:
  conf_threshold: 0.5      # Higher threshold = fewer false positives
  iou_threshold: 0.4       # Lower IoU = more detections
```

### Fast Processing

```yaml
processing:
  max_frames: 1000        # Process fewer frames
  output_fps: 15          # Lower FPS output
```

### Large Output

```yaml
ui:
  main_width: 1920         # Full HD width
  main_height: 1080       # Full HD height
```

## Troubleshooting

### Configuration Not Loading

1. Check file exists: `config/app_config.yaml`
2. Check YAML syntax (use online YAML validator)
3. Check file permissions
4. Check log file: `logs/app.log`

### Invalid Configuration Values

The application will raise `ConfigError` with details about the invalid value.

### Model Path Issues

Ensure model path is relative to project root or use absolute path.

### Output Directory Issues

The application will create the output directory if it doesn't exist.

