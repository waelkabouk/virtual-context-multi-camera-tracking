"""ByteTrack tracker configuration."""

from pathlib import Path
from ..utils.exceptions import ConfigError


def get_tracker_config_path(config_path: str = "config/bytetrack.yaml") -> str:
    """
    Get tracker config file path for Ultralytics.
    
    Args:
        config_path: Path to tracker YAML config file
        
    Returns:
        Path to tracker config file as string
        
    Raises:
        ConfigError: If config file does not exist
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise ConfigError(f"Tracker config file not found: {config_file}")
    return str(config_file)

