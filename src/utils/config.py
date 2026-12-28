"""Configuration management."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
from .exceptions import ConfigError


class Config:
    """Configuration manager for application settings."""
    
    def __init__(self, config_path: str = "config/app_config.yaml"):
        """
        Initialize configuration from YAML file.
        
        Args:
            config_path: Path to configuration YAML file
            
        Raises:
            ConfigError: If config file cannot be loaded or is invalid
        """
        self.config_path = Path(config_path)
        self._config: Dict[str, Any] = {}
        self.load()
    
    def load(self) -> None:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise ConfigError(f"Configuration file not found: {self.config_path}")
        
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self._config = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            raise ConfigError(f"Invalid YAML in config file: {e}") from e
        except Exception as e:
            raise ConfigError(f"Failed to load config file: {e}") from e
        
        self._validate()
    
    def _validate(self) -> None:
        """Validate required configuration sections."""
        required_sections = ['model', 'processing', 'ui', 'video']
        for section in required_sections:
            if section not in self._config:
                raise ConfigError(f"Missing required config section: {section}")
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value by dot-separated path.
        
        Args:
            key_path: Dot-separated path (e.g., 'model.conf_threshold')
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key_path.split('.')
        value = self._config
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    @property
    def model_path(self) -> str:
        """Get model file path."""
        return self.get('model.path', 'models/yolo11s.pt')
    
    @property
    def model_image_size(self) -> int:
        """Get network input width."""
        return self.get('model.image_size', 1216)
    
    @property
    def handoff_enabled(self) -> bool:
        """Get whether IDs are carried from one camera view to the next."""
        return bool(self.get('handoff.enabled', False))
    
    @property
    def handoff_reid_model(self) -> str:
        """Get vehicle re-ID model file path."""
        return self.get('handoff.reid_model', 'models/vehicle_reid.onnx')
    
    @property
    def model_conf_threshold(self) -> float:
        """Get model confidence threshold."""
        return self.get('model.conf_threshold', 0.1)
    
    @property
    def model_iou_threshold(self) -> float:
        """Get model IoU threshold."""
        return self.get('model.iou_threshold', 0.5)
    
    @property
    def model_tracker_config(self) -> str:
        """Get tracker configuration file path."""
        return self.get('model.tracker_config', 'config/bytetrack.yaml')
    
    @property
    def model_classes(self) -> List[str]:
        """Get list of classes to detect."""
        return self.get('model.classes', ['car', 'truck', 'bus', 'motorbike'])
    
    @property
    def processing_max_frames(self) -> int:
        """Get maximum frames to process."""
        return self.get('processing.max_frames', 3000)
    
    @property
    def processing_output_fps(self) -> int:
        """Get output video FPS."""
        return self.get('processing.output_fps', 30)
    
    @property
    def processing_output_codec(self) -> str:
        """Get output video codec."""
        return self.get('processing.output_codec', 'mp4v')
    
    @property
    def processing_output_dir(self) -> str:
        """Get output directory."""
        return self.get('processing.output_dir', 'data/output')
    
    @property
    def processing_output_filename(self) -> str:
        """Get output filename."""
        return self.get('processing.output_filename', 'result_video.mp4')
    
    @property
    def ui_main_width(self) -> int:
        """Get main result width."""
        return self.get('ui.main_width', 1500)
    
    @property
    def ui_main_height(self) -> int:
        """Get main height."""
        return self.get('ui.main_height', 300)
    
    @property
    def ui_window_size(self) -> List[int]:
        """Get window size [width, height]."""
        return self.get('ui.window_size', [1800, 800])
    
    @property
    def ui_num_cameras(self) -> int:
        """Get number of cameras."""
        return self.get('ui.num_cameras', 3)
    
    @property
    def video_supported_formats(self) -> List[str]:
        """Get list of supported video formats."""
        return self.get('video.supported_formats', ['.mp4', '.avi', '.mkv'])

