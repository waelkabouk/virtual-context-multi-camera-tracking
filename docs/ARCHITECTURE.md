# Architecture Documentation

## System Overview

The Multi-Camera Tracking application is built with a modular architecture separating concerns into distinct packages:

- **UI Layer**: PyQt5-based user interface
- **Processing Layer**: Video processing and frame manipulation
- **Vision Layer**: Object detection and tracking
- **Utils Layer**: Configuration, validation, and logging

## Component Diagram

```
┌─────────────────────────────────────────────────────────┐
│                    Application Entry                      │
│                      (src/main.py)                        │
└──────────────────────┬────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│                    Main Window                           │
│              (src/ui/main_window.py)                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │ Source Panel │  │ Source Panel │  │ Source Panel │ │
│  └──────────────┘  └──────────────┘  └──────────────┘ │
│  ┌──────────────────────────────────────────────────┐   │
│  │          Result Panel                            │   │
│  └──────────────────────────────────────────────────┘   │
└──────────────────────┬────────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
        ▼              ▼              ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│   Config     │ │   Detector   │ │   Worker     │
│   Manager    │ │   (YOLO)     │ │   Thread     │
└──────────────┘ └──────────────┘ └──────────────┘
```

## Package Structure

### UI Package (`src/ui/`)

**Responsibilities:**
- User interface components
- Video playback controls
- ROI selection
- Status display

**Components:**
- `main_window.py`: Main application window
- `video_panel.py`: Video panel base and derived classes
- `crop_rectangle.py`: Interactive ROI selection widget

### Processing Package (`src/processing/`)

**Responsibilities:**
- Video frame processing
- Frame normalization and stacking
- Background processing
- Frame synchronization

**Components:**
- `video_processor.py`: Video processing operations
- `frame_processor.py`: Frame I/O operations
- `worker_thread.py`: Background processing thread
- `frame_queue.py`: Multi-camera frame synchronization

### Vision Package (`src/vision/`)

**Responsibilities:**
- Object detection (YOLO)
- Object tracking (ByteTrack)
- Frame annotation

**Components:**
- `detector.py`: YOLO detector wrapper
- `tracker.py`: ByteTrack configuration
- `annotator.py`: Frame annotation utilities

### Utils Package (`src/utils/`)

**Responsibilities:**
- Configuration management
- Input validation
- Logging
- Exception handling

**Components:**
- `config.py`: Configuration loader
- `validators.py`: Input validation
- `exceptions.py`: Custom exceptions
- `logger.py`: Logging setup
- `constants.py`: Application constants

## Data Flow

### Video Processing Pipeline

```
1. User loads videos → SourceVideoPanel
2. User selects ROI → CropRectangle
3. User clicks "Process" → MainWindow
4. MainWindow creates ProcessingWorker
5. Worker reads frames → FrameProcessor
6. Worker normalizes frames → VideoProcessor
7. Worker stacks frames → VideoProcessor
8. Worker detects objects → ObjectDetector
9. Worker writes output → FrameProcessor
10. Worker emits signals → MainWindow updates UI
```

### Configuration Flow

```
1. Application starts → src/main.py
2. Load config → Config.load()
3. Validate config → Config._validate()
4. Create components with config → Dependency injection
```

## Threading Model

The application uses Qt's threading model:

- **Main Thread**: UI updates and user interaction
- **Worker Thread**: Video processing (ProcessingWorker)

Communication between threads uses Qt signals/slots:
- `progress_updated`: Frame processing progress
- `frame_processed`: Processed frame for preview
- `finished`: Processing completion
- `error`: Error notification

## Error Handling

Error handling follows a layered approach:

1. **Validation Layer**: Input validation (validators.py)
2. **Exception Layer**: Custom exceptions (exceptions.py)
3. **Logging Layer**: Error logging (logger.py)
4. **UI Layer**: User-friendly error messages

## Configuration System

Configuration is managed through YAML files:

- `config/app_config.yaml`: Main application settings
- `config/roi_presets.yaml`: ROI presets
- `config/bytetrack.yaml`: Tracker settings

Configuration is loaded once at startup and injected into components.

## Extension Points

### Adding New Processors

1. Create processor class in `src/processing/`
2. Add to `ProcessingWorker._process_frames()`
3. Add UI checkbox in `MainWindow._setup_ui()`

### Adding New Detectors

1. Create detector class in `src/vision/`
2. Implement `detect_and_track()` method
3. Update `ObjectDetector` or create new detector

### Adding New UI Components

1. Create widget in `src/ui/`
2. Add to `MainWindow` layout
3. Connect signals/slots

## Performance Considerations

- **Frame Processing**: Done in background thread to avoid UI blocking
- **Memory Management**: Explicit cleanup in `closeEvent()`
- **Frame Buffering**: FrameQueue manages multi-camera synchronization
- **GPU Acceleration**: YOLO automatically uses GPU if available

## Future Improvements

- Plugin system for processors
- Multiple detector support
- Real-time streaming support
- Export to multiple formats
- Batch processing mode

