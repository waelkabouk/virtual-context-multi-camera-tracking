"""ROI, start time and hand-off presets."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import os
import yaml
from .exceptions import ConfigError

PRESETS_PATH = "config/roi_presets.yaml"
USER_PRESETS_PATH = "config/user_presets.yaml"  # written by the application, apart from the commented file
LEGACY_PATH = "default_parameters.txt"
DEFAULT_PRESET = "default"


@dataclass
class Preset:
    """Settings for one set of videos."""
    name: str
    rois: List[Tuple[int, int, int, int]]
    start_times: List[str]
    videos: List[str] = field(default_factory=list)  # file names without extension
    handoff: List[Dict[str, Any]] = field(default_factory=list)
    # (view, (x1, y1, x2, y2)) of things in the videos that are mistaken for vehicles
    false_objects: List[Tuple[int, Tuple[float, ...]]] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, name: str, data: Any) -> 'Preset':
        """Build a preset from a list of views, or from a mapping with a "views" list."""
        settings = data if isinstance(data, dict) else {'views': data}
        try:
            views = settings['views']
            return cls(
                name=name,
                rois=[tuple(int(v) for v in view['roi']) for view in views],
                start_times=[str(view['start_time']) for view in views],
                videos=[str(video).lower() for video in settings.get('videos') or []],
                handoff=list(settings.get('handoff') or []),
                false_objects=[_false_object(item) for item in settings.get('false_objects') or []]
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ConfigError(f"Invalid preset '{name}': {e!r}") from e

    def to_yaml(self) -> Dict[str, Any]:
        """Get the mapping that from_yaml() reads."""
        data: Dict[str, Any] = {
            'videos': list(self.videos),
            'views': [{'roi': list(roi), 'start_time': time} for roi, time in zip(self.rois, self.start_times)]
        }
        if self.handoff:
            data['handoff'] = self.handoff
        if self.false_objects:
            data['false_objects'] = [{'view': view, 'box': list(box)} for view, box in self.false_objects]
        return data

    def matches(self, video_paths: Sequence[str]) -> bool:
        """Whether the preset was made for these videos."""
        return bool(self.videos) and self.videos == [Path(p or '').stem.lower() for p in video_paths]


def _false_object(item: Dict[str, Any]) -> Tuple[int, Tuple[float, ...]]:
    """Read an entry of "false_objects"."""
    view, box = int(item['view']), tuple(float(v) for v in item['box'])
    if view < 0 or len(box) != 4 or box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError(f"false object needs a view and a box x1, y1, x2, y2: {item}")
    return view, box


def load_presets(path: str = PRESETS_PATH) -> List[Preset]:
    """
    Load all presets.

    Args:
        path: Path to the presets YAML file

    Returns:
        List of presets

    Raises:
        ConfigError: If the file cannot be read or a preset is invalid
    """
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"Failed to load presets: {e}") from e
    return [Preset.from_yaml(name, preset) for name, preset in (data.get('presets') or {}).items()]


def choose_preset(presets: Sequence[Preset], video_paths: Sequence[str]) -> Preset:
    """
    Get the preset made for the loaded videos, or else the default one.

    Args:
        presets: Known presets
        video_paths: Loaded video of each panel, in order

    Returns:
        The preset to use

    Raises:
        ConfigError: If nothing fits and there is no default preset
    """
    for preset in presets:
        if preset.matches(video_paths):
            return preset
    for preset in presets:
        if preset.name == DEFAULT_PRESET:
            return preset
    raise ConfigError("No default preset found")


def _load_legacy_preset() -> Preset:
    """Load the old default_parameters.txt, with x, y, width, height, start time in each line."""
    try:
        with open(LEGACY_PATH, 'r', encoding='utf-8') as f:
            rows = [line.strip().split(',') for line in f]
        rows = [row for row in rows if len(row) >= 5]
        return Preset(
            name=DEFAULT_PRESET,
            rois=[tuple(int(v) for v in row[:4]) for row in rows],
            start_times=[row[4].strip() for row in rows]
        )
    except (OSError, ValueError) as e:
        raise ConfigError(f"Failed to load {LEGACY_PATH}: {e}") from e


def load_shipped_presets() -> List[Preset]:
    """Load the presets that the application does not change."""
    if not Path(PRESETS_PATH).exists() and Path(LEGACY_PATH).exists():
        return [_load_legacy_preset()]
    return load_presets(PRESETS_PATH)


def load_user_presets() -> List[Preset]:
    """Load the presets saved in the application."""
    return load_presets(USER_PRESETS_PATH) if Path(USER_PRESETS_PATH).exists() else []


def save_user_preset(preset: Preset) -> None:
    """
    Save a preset, replacing an earlier one with the same name.

    Raises:
        ConfigError: If the file cannot be read or written
    """
    presets = {p.name: p for p in load_user_presets()}
    presets[preset.name] = preset
    data = {'presets': {name: p.to_yaml() for name, p in presets.items()}}
    temporary = f"{USER_PRESETS_PATH}.tmp"
    try:
        with open(temporary, 'w', encoding='utf-8') as f:
            yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
        os.replace(temporary, USER_PRESETS_PATH)
    except OSError as e:
        raise ConfigError(f"Failed to save preset: {e}") from e
