# Development Guide

## Setup

### Prerequisites

- Python 3.7+
- pip
- Git

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd virtual-context-multi-camera-tracking
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Place YOLO model:
```bash
# Download YOLO model or place your model in models/
# Default: models/yolo11x.pt
```

## Project Structure

```
project_root/
├── src/                    # Source code
│   ├── main.py             # Entry point
│   ├── ui/                  # UI components
│   ├── processing/         # Video processing
│   ├── vision/              # Computer vision
│   └── utils/               # Utilities
├── config/                  # Configuration files
├── models/                  # Model files (gitignored)
├── data/                    # Data directories
│   ├── input/              # Input videos
│   └── output/             # Output videos
├── logs/                    # Log files
├── docs/                    # Documentation
├── requirements.txt         # Dependencies
└── README.md                # Main documentation
```

## Running the Application

### Development Mode

```bash
python -m src.main
```

or

```bash
python src/main.py
```

### Debug Mode

Set environment variable for debug logging:

```bash
# Linux/Mac
export LOG_LEVEL=DEBUG
python -m src.main

# Windows
set LOG_LEVEL=DEBUG
python -m src.main
```

## Code Style

### Python Style Guide

Follow PEP 8 with these additions:

- Use type hints for all function signatures
- Use docstrings (Google style) for all classes and functions
- Maximum line length: 100 characters
- Use `snake_case` for variables and functions
- Use `PascalCase` for classes

### Example

```python
from typing import List, Optional
import numpy as np

class ExampleProcessor:
    """Example processor class.
    
    This class demonstrates the coding style.
    """
    
    def process_frames(
        self,
        frames: List[np.ndarray],
        threshold: float = 0.5
    ) -> Optional[np.ndarray]:
        """
        Process frames with threshold.
        
        Args:
            frames: List of input frames
            threshold: Processing threshold
            
        Returns:
            Processed frame or None if processing fails
        """
        # Implementation
        pass
```

## Adding New Features

### Adding a New Processor

1. Create file in `src/processing/`:
```python
# src/processing/my_processor.py
from typing import List
import numpy as np

class MyProcessor:
    def process(self, frames: List[np.ndarray]) -> np.ndarray:
        # Implementation
        pass
```

2. Add to `ProcessingWorker`:
```python
# In src/processing/worker_thread.py
from .my_processor import MyProcessor

class ProcessingWorker(QThread):
    def __init__(self, ..., use_my_processor=False):
        self.my_processor = MyProcessor() if use_my_processor else None
```

3. Add UI checkbox in `MainWindow`:
```python
# In src/ui/main_window.py
self.my_processor_checkbox = QCheckBox("Use My Processor")
```

### Adding a New Detector

1. Create detector class in `src/vision/`:
```python
# src/vision/my_detector.py
class MyDetector:
    def detect(self, frame: np.ndarray) -> DetectionResult:
        # Implementation
        pass
```

2. Update `ObjectDetector` or create new detector wrapper

### Adding Configuration Options

1. Add to `config/app_config.yaml`:
```yaml
my_feature:
  enabled: true
  threshold: 0.5
```

2. Add to `Config` class:
```python
# In src/utils/config.py
@property
def my_feature_enabled(self) -> bool:
    return self.get('my_feature.enabled', False)
```

## Testing

### Manual Testing

1. Load test videos
2. Set ROI for each panel
3. Test each processing option
4. Verify output video

### Logging

Check logs in `logs/app.log` for debugging information.

## Debugging

### Common Issues

1. **ModuleNotFoundError**: Ensure you're running from project root
2. **ConfigError**: Check YAML syntax in config files
3. **VideoLoadError**: Verify video file paths and formats
4. **ModelLoadError**: Check model file path and format

### Debug Tools

- Use logger for debugging: `logger.debug("message")`
- Check Qt signals/slots connections
- Verify thread communication

## Building Distribution

### Creating Executable (Future)

Using PyInstaller:

```bash
pip install pyinstaller
pyinstaller --onefile --windowed src/main.py
```

## Contributing

1. Create feature branch
2. Make changes following code style
3. Test thoroughly
4. Update documentation
5. Submit pull request

## Code Review Checklist

- [ ] Code follows PEP 8
- [ ] Type hints added
- [ ] Docstrings added
- [ ] Error handling implemented
- [ ] Logging added
- [ ] Configuration options documented
- [ ] No hardcoded values
- [ ] Tests pass (if applicable)

## Performance Tips

- Use GPU for YOLO inference
- Limit `max_frames` for testing
- Use appropriate video codecs
- Monitor memory usage
- Profile with cProfile if needed

## Resources

- [PyQt5 Documentation](https://www.riverbankcomputing.com/static/Docs/PyQt5/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [Ultralytics YOLO](https://docs.ultralytics.com/)
- [ByteTrack Paper](https://arxiv.org/abs/2110.06864)

