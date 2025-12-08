"""ByteTrack tracker configuration."""

from pathlib import Path
from typing import Dict, Any
import yaml
from ..utils.exceptions import ConfigError


class TrackerConfig:
    """ByteTrack tracker configuration manager."""
    
    def __init__(self, config_path: str = "config/bytetrack.yaml"):
        """
        Initialize tracker configuration.
        
        Args:
            config_path: Path to tracker YAML config file
            
        Raises:
            ConfigError: If config file cannot be loaded
        """
        self.config_path = Path(config_path)
        self._config: Dict[str, Any] = {}
        self.load()
    
    def load(self) -> None:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise ConfigError(f"Tracker config file not found: {self.config_path}")
        
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self._config = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            raise ConfigError(f"Invalid YAML in tracker config: {e}") from e
        except Exception as e:
            raise ConfigError(f"Failed to load tracker config: {e}") from e
    
    def get_path(self) -> str:
        """Get tracker config file path for Ultralytics."""
        return str(self.config_path)
    
    @property
    def track_high_thresh(self) -> float:
        """Get high confidence threshold."""
        return self._config.get('track_high_thresh', 0.3)
    
    @property
    def track_low_thresh(self) -> float:
        """Get low confidence threshold."""
        return self._config.get('track_low_thresh', 0.2)
    
    @property
    def new_track_thresh(self) -> float:
        """Get new track threshold."""
        return self._config.get('new_track_thresh', 0.68)
    
    @property
    def track_buffer(self) -> int:
        """Get track buffer size."""
        return self._config.get('track_buffer', 100)
    
    @property
    def match_thresh(self) -> float:
        """Get match threshold."""
        return self._config.get('match_thresh', 0.9)
    
    @property
    def fuse_score(self) -> bool:
        """Get fuse score flag."""
        return self._config.get('fuse_score', True)
    
    @property
    def min_box_area(self) -> int:
        """Get minimum box area."""
        return self._config.get('min_box_area', 10)
    
    @property
    def frame_rate(self) -> int:
        """Get frame rate."""
        return self._config.get('frame_rate', 30)

