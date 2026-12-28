# Virtual Context of Multi-Cameras

A PyQt5-based desktop application for synchronized multi-camera video processing with YOLO object detection and ByteTrack tracking.

## Table of Contents

1. [Introduction](#introduction)
2. [Relation to the Thesis](#relation-to-the-thesis)
3. [Key Features](#key-features)
4. [Getting Started](#getting-started)
   - [Prerequisites](#prerequisites)
   - [Installation](#installation)
   - [Project Structure](#project-structure)
5. [Configuration](#configuration)
   - [Application Configuration](#application-configuration)
   - [ROI Presets](#roi-presets)
   - [Cross-Camera IDs](#cross-camera-ids)
   - [False Objects](#false-objects)
   - [ByteTrack Settings](#bytetrack-settings)
6. [Usage Guide](#usage-guide)
   - [Launching the Application](#launching-the-application)
   - [Loading and Navigating Videos](#loading-and-navigating-videos)
   - [Defining Regions of Interest (ROI)](#defining-regions-of-interest-roi)
   - [Processing Pipeline](#processing-pipeline)
   - [Result](#result)
7. [Architecture](#architecture)
8. [Development](#development)
9. [Troubleshooting & Tips](#troubleshooting--tips)
10. [Contributing](#contributing)

---

## Introduction

**Virtual Context of Multi-Cameras** is a PyQt5-based desktop application designed for synchronized processing of up to three video sources. It offers interactive ROI selection, video navigation controls, and a modular processing pipeline that includes frame normalization, horizontal stacking, and YOLO-based object detection with ByteTrack tracking. Processed outputs are previewed in real time and exported to a video file.

## Relation to the Thesis

This repository accompanies the MSc thesis _Virtual Context-Based Multi-Camera Vehicle Tracking_. The original
implementation is available under the tag
[`v1.0-thesis`](https://github.com/waelkabouk/virtual-context-multi-camera-tracking/tree/v1.0-thesis).

Version 2 keeps the core idea: the camera views are cropped, normalized and stacked into one frame, which YOLO processes in
a single pass. It has two modes, selected with `handoff.enabled` in `config/app_config.yaml`:

| | v1.0 (thesis) | v2, Virtual Context (default) | v2, with hand-off |
| --- | --- | --- | --- |
| YOLO passes per stacked frame | One | One | One |
| Tracking | ByteTrack over the stacked frame | ByteTrack over the stacked frame | ByteTrack, views kept apart |
| IDs between cameras | From ByteTrack alone | From ByteTrack alone | Matched by travel time and appearance |
| Re-identification network | No | No | Yes |
| Measured routes for each recording | No | No | Yes |
| Default model, input size | `yolo11x`, 640 | `yolo11s`, 1216 | `yolo11s`, 1216 |

The hand-off is an **extension and not part of the thesis method**, which works without re-identification.

The results reported in the thesis, including up to 81.3% cross-view identity consistency, apply to the original method
only. Version 2 has not been evaluated in the same way: its model, thresholds and processing differ in both modes. See
[CHANGELOG.md](CHANGELOG.md) for all changes.

## Key Features

- **Multi-Source Input**: Simultaneously load and synchronize three video files.
- **Interactive ROI**: Drag-and-resize translucent rectangles to specify processing regions.
- **Playback Controls**: Play all cameras in sync or one alone, step by frame, or enter a time.
- **Presets**: Apply and save ROI coordinates and start times.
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
- **Python**: 3.12 or 3.13, 64-bit (tested with 3.13). PyTorch 2.6 has no build for Python 3.14.
- **Dependencies**: see `requirements.txt`.
- **Hardware**:
  - NVIDIA GPU with 4 GB or more for real-time processing (tested: GTX 1650 Ti, above 30 FPS).
  - Without a CUDA GPU the application works, but far below real time.
- **Video Codecs**: Ensure OpenCV supports your video formats (e.g., via FFmpeg).

### Installation

1. **Clone Repository**
   ```bash
   git clone https://github.com/waelkabouk/virtual-context-multi-camera-tracking.git
   cd virtual-context-multi-camera-tracking
   ```
2. **(Optional) Create Virtual Environment**
   ```bash
   python -m venv venv     # Windows with several Python versions: py -3.13 -m venv venv
   # Activate venv
   source venv/bin/activate  # macOS/Linux
   venv\Scripts\activate   # Windows
   ```
3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   Check that PyTorch can use the GPU, this has to print `True`:
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```
4. **Place the Models** (not part of the repository)
   - `models/yolo11s.pt` from the [Ultralytics assets](https://github.com/ultralytics/assets/releases)
   - `models/vehicle_reid.onnx`, the `vehicle-reid-0001` network of the Open Model Zoo, needed only for the optional hand-off:
     [osnet_ain_x1_0_vehicle_reid.onnx](https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/vehicle-reid-0001/osnet_ain_x1_0_vehicle_reid.onnx)
     (rename the file)

### Project Structure

```
project_root/
├── src/                    # Source code
│   ├── main.py            # Application entry point
│   ├── ui/                 # UI components
│   │   ├── main_window.py # Main window
│   │   ├── video_panel.py # Video panels
│   │   ├── crop_rectangle.py # ROI widget
│   │   ├── transport.py   # Playback controls
│   │   └── theme.py       # Colours, stylesheet, icons
│   ├── processing/         # Video processing
│   │   ├── video_processor.py
│   │   ├── frame_processor.py
│   │   └── worker_thread.py
│   ├── vision/             # Computer vision
│   │   ├── detector.py    # YOLO detector
│   │   ├── tracker.py     # ByteTrack, separate for each view
│   │   ├── handoff.py     # Cross-camera IDs
│   │   ├── reid.py        # Vehicle appearance features
│   │   └── annotator.py   # Frame annotation
│   └── utils/              # Utilities
│       ├── config.py       # Configuration
│       ├── presets.py      # ROI and hand-off presets
│       ├── timecode.py     # Frame number <-> mm:ss.sss
│       ├── validators.py   # Validation
│       ├── logger.py       # Logging
│       └── exceptions.py   # Custom exceptions
├── config/                 # Configuration files
│   ├── app_config.yaml    # Main configuration
│   ├── roi_presets.yaml   # ROI presets
│   └── bytetrack.yaml      # Tracker config
├── models/                 # Model files (gitignored)
│   ├── yolo11s.pt
│   └── vehicle_reid.onnx
├── data/                   # Data directories
│   ├── input/             # Input videos
│   └── output/             # Output videos
├── logs/                   # Log files
├── CHANGELOG.md            # Changes since the thesis
│   ├── ARCHITECTURE.md
│   ├── CONFIGURATION.md
│   ├── DEVELOPMENT.md
│   └── API.md
├── requirements.txt        # Dependencies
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
  path: "models/yolo11s.pt"
  image_size: 1216        # close to the width of the composite, or distant vehicles are missed
  conf_threshold: 0.1     # at or below track_low_thresh, ByteTrack needs the weak boxes
  iou_threshold: 0.5
  classes: ["car", "truck", "bus", "motorbike"]

handoff:
  enabled: false          # true = cross-camera hand-off, not part of the thesis method
  reid_model: "models/vehicle_reid.onnx"

processing:
  max_frames: 3000
  output_fps: 30
  output_codec: "mp4v"
  output_dir: "data/output"
  output_filename: "result_video.mp4"
```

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

A preset can also name the videos it was made for. The application suggests the preset whose `videos` match the
file names of the loaded videos, or else `default`. `daytime` and `dusk` in the same file are complete examples:

```yaml
presets:
  daytime:
    videos: ["left_camera", "center_camera", "right_camera"]
    views:
      - roi: [0, 0, 500, 300]
        start_time: "00:00.500"
      # ... one entry per camera
    handoff:
      # ... routes, see below
```

The application also supports the legacy `default_parameters.txt` format as a fallback.

### Cross-Camera IDs

The hand-off is an optional extension and is off by default. Set `handoff.enabled: true` in `config/app_config.yaml` and
restart the application to use it. While it is off, one ByteTrack runs over the whole stacked frame, as in the thesis.

ByteTrack follows vehicles inside each view. When a vehicle leaves one view and appears in the next, the hand-off gives it
its old ID back. It compares the travel time and the appearance (vehicle re-identification network, colour and size) with
those of the vehicles that left recently. A new vehicle at a seam has no number for the first 8 to 12 frames, while it is
being identified, and for up to 90 frames if it stands still or is cut off at the seam. If no vehicle fits well enough, it
gets a new ID. If a later vehicle fits an ID clearly better than the one that got it, the ID moves to the later vehicle.

The `handoff` routes in the preset describe where vehicles leave and enter and how long they usually need. Set `queue: true`
and `wait_frames` where vehicles stop between two views, for example at a traffic light. Routes are valid
only for the videos, ROIs and relative start times they were measured with, so the hand-off switches itself off if any of
these differ, or if _Normalize videos_ or _Stack horizontally_ is not selected. The _Cross-camera IDs_ box shows whether it is on,
and why not. A new recording or camera angle needs its own routes. Without hand-off, ByteTrack runs over the whole composite.

### False Objects

The network mistakes some things for vehicles in every frame, for example a red shop front for a bus or the watermark of the
camera for a car. Their confidence is as high as that of real vehicles, so a higher threshold would lose vehicles too.
List them under `false_objects` in the preset of the videos instead:

```yaml
    false_objects:
      - {view: 2, box: [318, 157, 499, 202]}   # 0 = left, 1 = centre, 2 = right; x1, y1, x2, y2 like the ROIs
```

A detection is dropped if it covers the same area as such a box (IoU of 0.6 or more). Vehicles that pass in front of it are
kept. The list is used whenever the loaded videos match the preset, also with other regions or start points. A new
recording or camera angle needs its own list.

### ByteTrack Settings

Edit `config/bytetrack.yaml` to tune tracking parameters:

```yaml
tracker_type: 'bytetrack'
track_high_thresh: 0.3
track_low_thresh: 0.1
new_track_thresh: 0.5
track_buffer: 100
match_thresh: 0.8
fuse_score: False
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

1. **Open videos**: Click **Open videos…** (`Ctrl+O`) and select all files at once, or drop them on the window's camera
   panels. A file goes to the camera its name contains (left, center/centre, right), the others fill the free panels.
   **Open…** in a panel replaces one video.
2. **Apply a preset**: If a preset was made for the loaded videos it is selected, click **Apply** to use it.
   **Save as…** stores the current regions and start points in `config/user_presets.yaml`.
3. **Set the start points**: Find the same moment in each camera and click **Set start here**, or type the time into
   **Start**. Playing or moving a video does not change its start point.
4. **Check the synchronization**: The **All cameras** timeline plays all videos together from their start points.

Times are entered as `mm:ss.sss`, followed by Enter.

| Key | Action (all cameras in _Setup_, the output in _Result_) |
| --- | --- |
| `Space` | Play or pause |
| `←` / `→` | One frame back or forward, with `Shift` ten |
| `Home` | Go to the start |

### Defining Regions of Interest (ROI)

- Drag inside the region to move it, drag an edge or corner to resize it. **Reset region** selects the full frame.
- The region defines the crop for normalization. Its coordinates do not depend on the size of the window.

### Processing Pipeline

1. Choose the options, all are on at first:
   - **Normalize videos**: Crop each video to its region and give all the same height
   - **Stack horizontally**: Put the cameras side by side, otherwise only the first one is processed
   - **Detect and track vehicles**
2. **Cross-camera IDs** shows whether vehicles will keep their ID between cameras. If not, it names the reason and, where
   possible, offers a button that fixes it.
3. Click **Process videos**. If the button is disabled, the text above it says what is missing.
4. The result is shown while it is made, with the speed and the remaining time. After **Cancel** the finished part is kept.

### Result

- Every run writes a new file, `result_video_<date>_<time>.mp4`, in `data/output`. Delete old ones when you no longer
  need them. **Open folder** and **Save copy as…** are next to the file name.
- Each vehicle ID has its own colour in all cameras. Grey boxes are vehicles that are still being identified.
- **Vehicles that changed camera** lists every recognized vehicle. Select a row to jump to that moment.

## Architecture

The application follows a modular architecture:

- **UI Layer** (`src/ui/`): PyQt5 user interface components
- **Processing Layer** (`src/processing/`): Video processing and frame manipulation
- **Vision Layer** (`src/vision/`): Object detection and tracking
- **Utils Layer** (`src/utils/`): Configuration, validation, and logging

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

## Troubleshooting & Tips

### Common Issues

- **ModuleNotFoundError**: Ensure you're running from project root directory
- **Below 30 FPS**: Check that the log says `YOLO runs on NVIDIA ...` and that the laptop is plugged in
- **Cross-camera IDs off**: The _Cross-camera IDs_ box and `logs/app.log` name the reason
- **Model Errors**: Verify model path in `config/app_config.yaml` and file exists
- **ConfigError**: Check YAML syntax in configuration files
- **Video I/O Issues**: Ensure correct codecs and file access permissions
- **ROI Malfunction**: Check panel/frame size alignment
- **Processing Hangs**: Check logs in `logs/app.log` for errors

### Performance Tips

- **GPU Acceleration**: YOLO automatically uses GPU if CUDA is available
- **Reduce Frame Count**: Lower `max_frames` in config for faster testing
- **Model and image size**: `yolo11s.pt` at 1216 finds more vehicles than `yolo11x.pt` at 640 and is faster. Do not use
  half precision on GTX 16xx cards, it is several times slower there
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

## License

Copyright (C) 2025-2026 Wael Kabouk

This project is licensed under the GNU Affero General Public License v3.0, see [LICENSE](LICENSE). The libraries and models
it uses have their own licenses.

The same license applies to the original thesis implementation, tag `v1.0-thesis`, which does not contain a license file
itself.

## Acknowledgments

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [ByteTrack](https://github.com/ifzhang/ByteTrack)
- [PyQt5](https://www.riverbankcomputing.com/software/pyqt/)
- [OpenCV](https://opencv.org/)
