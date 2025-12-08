# Virtual Context of Multi-Cameras

A PyQt5-based desktop application for synchronized multi-camera video processing with YOLO object detection and ByteTrack tracking.

## Table of Contents

1. [Introduction](#introduction)
2. [Key Features](#key-features)
3. [Getting Started](#getting-started)
   - [Prerequisites](#prerequisites)
   - [Installation](#installation)
   - [Project Structure](#project-structure)
4. [Configuration](#configuration)
   - [Application Configuration](#application-configuration)
   - [ROI Presets](#roi-presets)
   - [ByteTrack Settings](#bytetrack-settings)
5. [Usage Guide](#usage-guide)
   - [Launching the Application](#launching-the-application)
   - [Loading and Navigating Videos](#loading-and-navigating-videos)
   - [Defining Regions of Interest (ROI)](#defining-regions-of-interest-roi)
   - [Processing Pipeline](#processing-pipeline)
   - [Result Panel Playback](#result-panel-playback)
6. [Architecture](#architecture)
7. [Development](#development)
8. [Troubleshooting & Tips](#troubleshooting--tips)
9. [Contributing](#contributing)
10. [Documentation](#documentation)

---

## Introduction

**Virtual Context of Multi-Cameras** is a PyQt5-based desktop application designed for synchronized processing of up to three video sources. It offers interactive ROI selection, video navigation controls, and a modular processing pipeline that includes frame normalization, horizontal stacking, and YOLO-based object detection with ByteTrack tracking. Processed outputs are previewed in real time and exported to a video file.

## Key Features

- **Multi-Source Input**: Simultaneously load and synchronize three video files.
- **Interactive ROI**: Drag-and-resize translucent rectangles to specify processing regions.
- **Standard Controls**: Play, pause, stop, and frame-wise navigation via sliders and timestamp input.
- **Preset Loading**: Import ROI coordinates and start times from YAML configuration.
- **Modular Architecture**: Clean separation of UI, processing, and vision components.
- **Background Processing**: Non-blocking video processing with progress updates.
- **Modular Pipeline**:
  - _Normalization_: Crop and resize frames to consistent dimensions.
  - _Stacking_: Concatenate frames horizontally or process primary source only.
  - _Detection_: Apply Ultralytics YOLO and ByteTrack for object detection and tracking.
- **Real-Time Preview**: Stream processed frames to a dedicated result panel during execution.
- **Output Export**: Save and reload the result video (configurable output path).
- **Robust Cleanup**: Ensures all video captures and GUI resources are released on exit.
- **Comprehensive Logging**: Structured logging with file and console output.
- **Type Safety**: Full type hints throughout the codebase.

## Getting Started

### Prerequisites

- **Operating System**: Windows, macOS, or Linux with GUI support.
- **Python**: 3.7 or newer.
- **Dependencies**:
  - PyQt5
  - opencv-python
  - numpy
  - cvzone
  - ultralytics
- **Hardware**:
  - CPU for video I/O.
  - (Optional) CUDA-enabled GPU for accelerated YOLO inference.
- **Video Codecs**: Ensure OpenCV supports your video formats (e.g., via FFmpeg).

### Installation

1. **Clone Repository**
   ```bash
   git clone https://github.com/wael-kabouk/virtual_context.git
   cd https://github.com/wael-kabouk/virtual_context.git
   ```
2. **(Optional) Create Virtual Environment**
   ```bash
   python -m venv venv
   # Activate venv
   source venv/bin/activate  # macOS/Linux
   venv\Scripts\activate   # Windows
   ```
3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   Or manually:
   ```bash
   pip install PyQt5 opencv-python numpy cvzone ultralytics
   ```
4. **Place Configuration Files**
   - YOLO model (e.g., `models/yolo11x.pt`)
   - Configuration files are in `config/` directory (created automatically)

### Project Structure

```
project_root/
├── src/                    # Source code
│   ├── main.py            # Application entry point
│   ├── ui/                 # UI components
│   │   ├── main_window.py # Main window
│   │   ├── video_panel.py # Video panels
│   │   └── crop_rectangle.py # ROI widget
│   ├── processing/         # Video processing
│   │   ├── video_processor.py
│   │   ├── frame_processor.py
│   │   └── worker_thread.py
│   ├── vision/             # Computer vision
│   │   ├── detector.py    # YOLO detector
│   │   ├── tracker.py     # ByteTrack config
│   │   └── annotator.py   # Frame annotation
│   └── utils/              # Utilities
│       ├── config.py       # Configuration
│       ├── validators.py   # Validation
│       ├── logger.py       # Logging
│       └── exceptions.py   # Custom exceptions
├── config/                 # Configuration files
│   ├── app_config.yaml    # Main configuration
│   ├── roi_presets.yaml   # ROI presets
│   └── bytetrack.yaml      # Tracker config
├── models/                 # Model files (gitignored)
│   └── yolo11x.pt
├── data/                   # Data directories
│   ├── input/             # Input videos
│   └── output/             # Output videos
├── logs/                   # Log files
├── docs/                   # Documentation
│   ├── ARCHITECTURE.md
│   ├── CONFIGURATION.md
│   ├── DEVELOPMENT.md
│   └── API.md
├── requirements.txt        # Dependencies
├── MIGRATION.md            # Migration guide
└── README.md               # This document
```

## Configuration

The application uses YAML-based configuration files in the `config/` directory.

### Application Configuration

Edit `config/app_config.yaml` to configure:

- **Model settings**: Path, confidence threshold, IoU threshold, classes
- **Processing settings**: Max frames, output FPS, codec, output directory
- **UI settings**: Panel dimensions, window size, number of cameras

Example:

```yaml
model:
  path: "models/yolo11x.pt"
  conf_threshold: 0.3
  iou_threshold: 0.5
  classes: ["car", "truck", "bus", "motorbike"]

processing:
  max_frames: 3000
  output_fps: 30
  output_codec: "mp4v"
  output_dir: "data/output"
  output_filename: "result_video.mp4"
```

See [CONFIGURATION.md](docs/CONFIGURATION.md) for complete reference.

### ROI Presets

Define ROI presets in `config/roi_presets.yaml`:

```yaml
presets:
  default:
    - roi: [0, 0, 500, 300]
      start_time: "00:00.500"
    - roi: [107, 0, 345, 297]
      start_time: "00:02.000"
    - roi: [111, 0, 389, 291]
      start_time: "00:03.300"
```

The application also supports the legacy `default_parameters.txt` format as a fallback.

### ByteTrack Settings

Edit `config/bytetrack.yaml` to tune tracking parameters:

```yaml
tracker_type: 'bytetrack'
track_high_thresh: 0.3
track_low_thresh: 0.2
new_track_thresh: 0.68
track_buffer: 100
match_thresh: 0.9
fuse_score: True
min_box_area: 10
frame_rate: 30
```

## Usage Guide

### Launching the Application

```bash
python -m src.main
```

or

```bash
python src/main.py
```

This initializes the Qt event loop and displays the main window.

### Loading and Navigating Videos

1. **Open Video**: Click per-panel button to select a file.
2. **Navigate**: Play, pause, stop, or drag the slider.
3. **Seek by Timestamp**: Enter `mm:ss.sss` and click **Seek**.

### Defining Regions of Interest (ROI)

- Drag the center of the blue rectangle to move.
- Drag corners to resize.
- The ROI defines the crop for normalization.

### Processing Pipeline

1. Set desired options:
   - **Normalize Videos**: Crop and resize frames to ROI
   - **Stack Horizontally**: Concatenate frames side-by-side
   - **Apply YOLO**: Detect and track objects
2. Click **Process Videos**.
3. Processing runs in background thread:
   - Captures starting frame indexes from sliders
   - Calculates minimum frame range (capped at configured max_frames)
   - Initializes/updates the result panel
   - Iterates: read, crop, resize, stack, detect, track, preview, and write frames
   - Updates progress in real-time
   - Maintains UI responsiveness (non-blocking)
4. On finish, output is saved and loaded for playback.

### Result Panel Playback

Use the same controls as source panels to review the exported video.

## Architecture

The application follows a modular architecture:

- **UI Layer** (`src/ui/`): PyQt5 user interface components
- **Processing Layer** (`src/processing/`): Video processing and frame manipulation
- **Vision Layer** (`src/vision/`): Object detection and tracking
- **Utils Layer** (`src/utils/`): Configuration, validation, and logging

See [ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed architecture documentation.

## Development

### Setup Development Environment

1. Clone the repository
2. Create virtual environment: `python -m venv venv`
3. Install dependencies: `pip install -r requirements.txt`
4. Run application: `python -m src.main`

### Code Style

- Follow PEP 8
- Use type hints for all functions
- Add docstrings (Google style)
- Use `snake_case` for variables, `PascalCase` for classes

See [DEVELOPMENT.md](docs/DEVELOPMENT.md) for development guidelines.

## Documentation

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) - System architecture and design
- [CONFIGURATION.md](docs/CONFIGURATION.md) - Configuration reference
- [DEVELOPMENT.md](docs/DEVELOPMENT.md) - Development guide
- [API.md](docs/API.md) - API documentation
- [MIGRATION.md](MIGRATION.md) - Migration guide from old version

## Troubleshooting & Tips

### Common Issues

- **ModuleNotFoundError**: Ensure you're running from project root directory
- **Model Errors**: Verify model path in `config/app_config.yaml` and file exists
- **ConfigError**: Check YAML syntax in configuration files
- **Video I/O Issues**: Ensure correct codecs and file access permissions
- **ROI Malfunction**: Check panel/frame size alignment
- **Processing Hangs**: Check logs in `logs/app.log` for errors

### Performance Tips

- **GPU Acceleration**: YOLO automatically uses GPU if CUDA is available
- **Reduce Frame Count**: Lower `max_frames` in config for faster testing
- **Lighter Models**: Use smaller YOLO models (yolo11n instead of yolo11x)
- **Codec Selection**: Try different codecs (XVID, H264) if export fails
- **Memory Issues**: Reduce `max_frames` or process shorter video segments

### Logging

Check `logs/app.log` for detailed error messages and debugging information.

## Contributing

1. Fork the repository and create a feature branch
2. Follow the code style guidelines (PEP 8, type hints, docstrings)
3. Test your changes thoroughly
4. Update documentation if needed
5. Submit a detailed pull request

See [DEVELOPMENT.md](docs/DEVELOPMENT.md) for contribution guidelines.

## License

[Add your license information here]

## Acknowledgments

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [ByteTrack](https://github.com/ifzhang/ByteTrack)
- [PyQt5](https://www.riverbankcomputing.com/software/pyqt/)
- [OpenCV](https://opencv.org/)

---

_For detailed API documentation, see [docs/API.md](docs/API.md)_
