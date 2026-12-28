"""ByteTrack wrapper that keeps the camera views of the composite frame apart."""

from pathlib import Path
from types import SimpleNamespace
from typing import List, Sequence
import numpy as np
import yaml
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ..utils.exceptions import ConfigError

# Extra horizontal distance put between camera views before association, so that
# IoU matching can never carry an ID over a seam by accident. Crossing a seam is
# decided only by SeamHandoff.
VIEW_GAP = 10000

REQUIRED_KEYS = (
    'track_high_thresh', 'track_low_thresh', 'new_track_thresh',
    'track_buffer', 'match_thresh', 'fuse_score'
)


def get_tracker_config_path(config_path: str = "config/bytetrack.yaml") -> str:
    """
    Get tracker config file path.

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


def view_index(boxes: np.ndarray, seams: Sequence[int]) -> np.ndarray:
    """
    Get the camera view index of each box from its horizontal centre.

    Args:
        boxes: Array (N, 4+) of boxes starting with x1, y1, x2, y2
        seams: X positions of the boundaries between views

    Returns:
        Array (N,) of view indexes
    """
    centers = (boxes[:, 0] + boxes[:, 2]) / 2
    return np.searchsorted(np.asarray(seams, dtype=float), centers, side='right')


class VehicleTracker:
    """ByteTrack with per-view association on one composite frame."""

    def __init__(self, config_path: str, seams: Sequence[int] = (), frame_rate: int = 30):
        """
        Initialize tracker. IDs start from 1 for every new instance.

        Args:
            config_path: Path to ByteTrack YAML config
            seams: X positions of the boundaries between views
            frame_rate: Rate at which update() is called

        Raises:
            ConfigError: If the config file is missing or incomplete
        """
        with open(get_tracker_config_path(config_path), 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f) or {}
        missing = [key for key in REQUIRED_KEYS if key not in config]
        if missing:
            raise ConfigError(f"Missing tracker settings in {config_path}: {', '.join(missing)}")

        self.min_box_area = config.get('min_box_area', 0)
        self.seams: List[int] = list(seams)
        self._tracker = BYTETracker(SimpleNamespace(**config), frame_rate=frame_rate)

    def update(self, detections: np.ndarray) -> np.ndarray:
        """
        Associate the detections of one frame.

        Args:
            detections: Array (N, 6) of x1, y1, x2, y2, confidence, class

        Returns:
            Array (M, 7) of x1, y1, x2, y2, track_id, confidence, class
        """
        dets = np.array(detections, dtype=np.float32).reshape(-1, 6)
        area = (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1])
        dets = dets[area > self.min_box_area]
        dets[:, [0, 2]] += (view_index(dets, self.seams) * VIEW_GAP)[:, None]

        tracks = self._tracker.update(Boxes(dets, orig_shape=(1, 1)))
        if len(tracks) == 0:
            return np.empty((0, 7), dtype=np.float32)

        tracks = np.array(tracks[:, :7])
        views = np.floor((tracks[:, 0] + tracks[:, 2]) / 2 / VIEW_GAP)
        # Predicted boxes may lean a little over the left edge of their view
        views = np.clip(views, 0, len(self.seams))
        tracks[:, [0, 2]] -= (views * VIEW_GAP)[:, None]
        return tracks
