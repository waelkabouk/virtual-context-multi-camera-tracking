"""Main application window."""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple
import shutil
import time
import cv2
from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout,
    QHeaderView, QInputDialog, QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget
)
from ..utils.config import Config
from ..utils.exceptions import ConfigError, ProcessingError
from ..utils.logger import setup_logger
from ..utils.presets import (
    Preset, choose_preset, load_shipped_presets, load_user_presets, save_user_preset
)
from ..utils.timecode import frame_to_timestamp, timestamp_to_frame
from ..vision.detector import ObjectDetector
from ..vision.handoff import HandoffRoute
from ..processing.video_processor import VideoProcessor
from ..processing.worker_thread import ProcessingWorker
from .theme import set_property
from .transport import PlaybackClock, Transport
from .video_panel import ResultVideoPanel, SourceVideoPanel
from .workers.detector_loader import DetectorLoaderWorker
from .workers.result_loader import ResultLoaderWorker

logger = setup_logger()

# Start frames may differ this much from the preset before hand-off is switched off
START_TOLERANCE_FRAMES = 3

SIDEBAR_WIDTH = 260
MESSAGE_MS = 8000
PROGRESS_INTERVAL = 0.25   # seconds between updates of the speed and remaining time
SPEED_WINDOW = 40          # updates over which the speed is averaged
CAMERA_NAMES = {2: ["Left", "Right"], 3: ["Left", "Centre", "Right"]}


@dataclass
class HandoffStatus:
    """Whether vehicles keep their IDs from one camera to the next, or why not."""
    routes: List[HandoffRoute] = field(default_factory=list)
    reason: str = ""
    fix: str = ""  # "options", "preset" or nothing the application could do
    preset: Optional[Preset] = None


def _label(text: str = "", tone: str = "", name: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setObjectName(name)
    set_property(label, "tone", tone)
    return label


def _button(text: str, handler, tooltip: str = "") -> QPushButton:
    button = QPushButton(text)
    button.setToolTip(tooltip)
    # Clicked with the mouse, a button must not take the space key away from playback
    button.setFocusPolicy(Qt.TabFocus)
    button.clicked.connect(lambda: handler())
    return button


def _card(*widgets: QWidget) -> QFrame:
    card = QFrame()
    card.setObjectName("card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(12, 10, 12, 12)
    layout.setSpacing(8)
    for widget in widgets:
        layout.addWidget(widget)
    return card


class VideoPlayerApp(QMainWindow):
    """Main application window."""

    def __init__(self, config: Optional[Config] = None):
        """
        Initialize main window.

        Args:
            config: Configuration object (creates default if None)
        """
        super().__init__()
        self.config = config or Config()
        self.worker: Optional[ProcessingWorker] = None
        self.detector: Optional[ObjectDetector] = None
        self.detector_loader: Optional[DetectorLoaderWorker] = None
        self.result_loader: Optional[ResultLoaderWorker] = None
        self.output_path: Optional[Path] = None
        self.output_fps = self.config.processing_output_fps
        self.shared_position = 0
        self._handoff_rows: Dict[int, int] = {}  # tracker ID in the view left -> table row
        self._speed: Deque[Tuple[float, int]] = deque(maxlen=SPEED_WINDOW)
        self._all_loaded = False

        self.shipped_presets: List[Preset] = []
        self.user_presets: List[Preset] = []

        self._setup_ui()
        self._load_presets()
        self._load_detector_async()
        self._refresh()
        logger.info("Application initialized")

    # ------------------------------------------------------------------ layout

    def _setup_ui(self) -> None:
        """Set up UI components."""
        self.setWindowTitle("Virtual Context of Multi-Cameras")
        available = QApplication.primaryScreen().availableGeometry()
        width, height = self.config.ui_window_size
        # Leave room for the title bar
        self.resize(min(width, available.width() - 20), min(height, available.height() - 50))
        self.move(available.x() + (available.width() - self.width()) // 2, available.y() + 5)

        central = QWidget()
        central.setFocusPolicy(Qt.StrongFocus)
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(12, 10, 12, 4)
        main_layout.addLayout(self._build_top_bar())

        self.tabs = QTabWidget()
        self.tabs.tabBar().setFocusPolicy(Qt.TabFocus)
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.setup_page = self._build_setup_page()
        self.tabs.addTab(self.setup_page, "Setup")
        self.tabs.addTab(self._build_result_page(), "Result")
        self.tabs.currentChanged.connect(lambda _: self._pause_all())

        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self.tabs, 1)
        body.addWidget(self._build_sidebar())
        main_layout.addLayout(body, 1)
        self.statusBar().setSizeGripEnabled(False)
        central.setFocus()

    def _build_top_bar(self) -> QHBoxLayout:
        self.open_button = _button("Open videos…", self.open_videos,
                                   "Choose the videos of all cameras at once (Ctrl+O)")
        self.preset_box = QComboBox()
        self.preset_box.setMinimumWidth(170)
        self.preset_box.setFocusPolicy(Qt.TabFocus)
        self.preset_box.currentIndexChanged.connect(lambda _: self._refresh())
        self.apply_button = _button("Apply", self.apply_selected_preset,
                                    "Use the regions and start points of this preset")
        self.save_button = _button("Save as…", self.save_preset,
                                   "Save the current regions and start points as a preset")
        self.preset_hint = _label(tone="good")
        self.preset_hint.setWordWrap(False)
        self.detector_label = _label()
        self.detector_label.setWordWrap(False)

        bar = QHBoxLayout()
        bar.addWidget(self.open_button)
        bar.addSpacing(16)
        bar.addWidget(QLabel("Preset"))
        for widget in (self.preset_box, self.apply_button, self.save_button, self.preset_hint):
            bar.addWidget(widget)
        bar.addStretch()
        bar.addWidget(self.detector_label)
        return bar

    def _build_setup_page(self) -> QWidget:
        count = self.config.ui_num_cameras
        names = CAMERA_NAMES.get(count, [f"Camera {i + 1}" for i in range(count)])
        self.roi_size = (self.config.ui_main_width // count, self.config.ui_main_height)
        self.panels: List[SourceVideoPanel] = []
        cameras = QHBoxLayout()
        cameras.setSpacing(10)
        for name in names:
            panel = SourceVideoPanel(name, *self.roi_size, self.config.video_supported_formats)
            panel.changed.connect(self._on_source_changed)
            panel.message.connect(self._show_message)
            panel.files_dropped.connect(self._on_files_dropped)
            panel.playback_started.connect(lambda playing=panel: self._pause_all(playing))
            self.panels.append(panel)
            cameras.addWidget(panel, 1)

        self.shared_transport = Transport(home_tooltip="Go to the start points")
        self.shared_transport.play_clicked.connect(self._toggle_shared_playback)
        self.shared_transport.seek_requested.connect(self._show_shared)
        self.shared_transport.step_requested.connect(self._step_shared)
        self.shared_transport.home_clicked.connect(lambda: self._show_shared(0))
        self.shared_clock = PlaybackClock(self)
        self.shared_clock.tick.connect(self._on_shared_tick)
        title = _label("All cameras", name="title")
        title.setToolTip("Plays the cameras together, each from its start point, as they will be processed")
        title.setWordWrap(False)
        shared = QFrame()
        shared.setObjectName("card")
        row = QHBoxLayout(shared)
        row.setContentsMargins(12, 8, 12, 8)
        row.addWidget(title)
        row.addWidget(self.shared_transport, 1)

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(10)
        layout.addLayout(cameras, 1)
        layout.addWidget(shared)
        return page

    def _build_result_page(self) -> QWidget:
        width, height = self.config.ui_main_width, self.config.ui_main_height
        self.result_panel = ResultVideoPanel(width, height)
        self.result_panel.playback_started.connect(lambda: self._pause_all(self.result_panel))

        self.output_label = _label("No result yet", "muted")
        self.output_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.folder_button = _button("Open folder", self._open_output_folder)
        self.copy_button = _button("Save copy as…", self._save_output_copy)
        output = QHBoxLayout()
        output.addWidget(self.output_label, 1)
        output.addWidget(self.folder_button)
        output.addWidget(self.copy_button)

        self.handoff_title = _label("Vehicles that changed camera", name="title")
        self.handoff_table = QTableWidget(0, 3)
        self.handoff_table.setHorizontalHeaderLabels(["Time", "Vehicle ID", "Route"])
        self.handoff_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.handoff_table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.handoff_table.verticalHeader().hide()
        self.handoff_table.setShowGrid(False)
        self.handoff_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.handoff_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.handoff_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.handoff_table.setToolTip("Select a row to see the vehicle in the result")
        self.handoff_table.itemSelectionChanged.connect(self._show_selected_handoff)
        self.handoff_hint = _label(tone="muted")

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(self.result_panel, 3)
        layout.addLayout(output)
        layout.addWidget(self.handoff_title)
        layout.addWidget(self.handoff_hint)
        layout.addWidget(self.handoff_table, 2)
        return page

    def _build_sidebar(self) -> QWidget:
        self.normalize_checkbox = QCheckBox("Normalize videos")
        self.normalize_checkbox.setToolTip("Crop each video to its region and give all the same height")
        self.stack_checkbox = QCheckBox("Stack horizontally")
        self.stack_checkbox.setToolTip("Put the cameras side by side. Otherwise only the first one is processed.")
        self.yolo_checkbox = QCheckBox("Detect and track vehicles")
        self.option_boxes = (self.normalize_checkbox, self.stack_checkbox, self.yolo_checkbox)
        for box in self.option_boxes:
            box.setChecked(True)
            box.setFocusPolicy(Qt.TabFocus)
            box.toggled.connect(lambda _: self._refresh())

        self.handoff_state = _label()
        self.handoff_reason = _label(tone="muted")
        self.handoff_fix_button = _button("", self._fix_handoff)

        self.ready_label = _label(tone="muted")
        self.process_button = _button("Process videos", self._on_process_clicked)
        self.process_button.setObjectName("primary")
        self.progress_bar = QProgressBar()
        self.progress_label = _label(tone="muted")
        self.progress_bar.hide()
        self.progress_label.hide()

        sidebar = QWidget()
        sidebar.setFixedWidth(SIDEBAR_WIDTH)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(_card(_label("Options", name="title"), *self.option_boxes))
        layout.addWidget(_card(_label("Cross-camera IDs", name="title"), self.handoff_state,
                               self.handoff_reason, self.handoff_fix_button))
        layout.addStretch()
        layout.addWidget(_card(self.ready_label, self.progress_bar, self.progress_label, self.process_button))
        return sidebar

    # ------------------------------------------------------------------- state

    @property
    def is_processing(self) -> bool:
        """Whether a run is in progress."""
        return self.worker is not None

    def _show_message(self, text: str) -> None:
        """Show a passing message in the status bar."""
        self.statusBar().showMessage(text, MESSAGE_MS)

    def _missing(self) -> str:
        """Say what is needed before processing can start, or nothing."""
        if any(panel.is_loading for panel in self.panels):
            return "Loading videos…"
        empty = [panel.name.lower() for panel in self.panels if not panel.has_video]
        if empty:
            return f"Still needed: {', '.join(empty)} video"
        if self.result_loader is not None:
            return "Loading the result…"
        if self.yolo_checkbox.isChecked() and self.detector is None:
            if self.detector_loader is not None:
                return "Waiting for the detector…"
            return "The detector could not be loaded. Switch off vehicle detection to process without it."
        if (self.stack_checkbox.isChecked() and not self.normalize_checkbox.isChecked()
                and len({panel.frame_height for panel in self.panels}) > 1):
            return "The videos have different heights. Stacking them needs Normalize videos."
        return ""

    def _refresh(self) -> None:
        """Bring all controls in line with the current state."""
        busy = self.is_processing
        loaded = all(panel.has_video for panel in self.panels)
        missing = self._missing()

        self.setup_page.setEnabled(not busy)
        for widget in (self.open_button, self.preset_box, *self.option_boxes):
            widget.setEnabled(not busy)
        self.apply_button.setEnabled(not busy and loaded and self.preset_box.count() > 0)
        self.save_button.setEnabled(not busy and loaded)
        self.shared_transport.setEnabled(loaded)

        preset = self._selected_preset()
        matches = loaded and preset is not None and preset.matches(self._video_paths())
        self.preset_hint.setText("" if not matches else
                                 "Matches your videos" if not self._is_applied(preset) else "Applied")

        if not busy:
            self._style_process_button("Process videos", "primary")
            self.process_button.setEnabled(not missing)
            self.ready_label.setText(missing or "Ready to process")
            set_property(self.ready_label, "tone", "muted" if missing else "good")
            self._show_handoff_status(self._handoff_status())
        has_output = self.output_path is not None and not busy
        self.folder_button.setEnabled(has_output)
        self.copy_button.setEnabled(has_output)

    def _style_process_button(self, text: str, name: str) -> None:
        self.process_button.setText(text)
        self.process_button.setObjectName(name)
        self.process_button.style().unpolish(self.process_button)
        self.process_button.style().polish(self.process_button)

    def _on_source_changed(self) -> None:
        """React to a new video, region or start point."""
        loaded = all(panel.has_video for panel in self.panels)
        if loaded:
            length = min(panel.total_frames - panel.start_frame for panel in self.panels)
            self.shared_clock.stop()
            self.shared_transport.set_playing(False)
            self.shared_transport.set_total(length, self.panels[0].fps)
            self.shared_position = min(self.shared_position, length - 1)
            self.shared_transport.set_position(self.shared_position)
            if not self._all_loaded:
                self._suggest_preset()
        self._all_loaded = loaded and not any(panel.is_loading for panel in self.panels)
        self._refresh()

    def _show_handoff_status(self, status: HandoffStatus) -> None:
        self.handoff_state.setText("On" if status.routes else "Off")
        set_property(self.handoff_state, "tone", "good" if status.routes else "warning")
        self.handoff_reason.setText(
            "Vehicles keep their ID from one camera to the next." if status.routes else status.reason)
        self.handoff_fix_button.setVisible(bool(status.fix))
        self.handoff_fix_button.setText(
            "Switch on the needed options" if status.fix == "options"
            else f"Apply preset '{status.preset.name}'" if status.preset else "")

    def _handoff_status(self) -> HandoffStatus:
        """
        Get the routes for carrying IDs between views.

        The routes are only valid for the videos, ROIs and synchronization they
        were measured with, anything else would produce wrong IDs.
        """
        if not self.config.handoff_enabled:
            return HandoffStatus(reason="Switched off in config/app_config.yaml")
        if not all(panel.has_video for panel in self.panels):
            return HandoffStatus(reason="Load all videos first")
        if self.detector is None:
            return HandoffStatus(reason="Needs the detector")
        if self.detector.embedder is None:
            return HandoffStatus(reason=f"{self.config.handoff_reid_model} not found")

        presets = [preset for preset in self.shipped_presets + self.user_presets
                   if preset.handoff and preset.matches(self._video_paths())]
        if not presets:
            return HandoffStatus(reason="No routes are known for these videos")
        if not all(box.isChecked() for box in self.option_boxes):
            return HandoffStatus(reason="Needs all three options above", fix="options")
        for preset in presets:
            if self._is_applied(preset):
                try:
                    return HandoffStatus([HandoffRoute.from_dict(route) for route in preset.handoff],
                                         preset=preset)
                except ConfigError as e:
                    return HandoffStatus(reason=str(e))
        preset = presets[0]
        what = "Start points" if self._has_rois_of(preset) else "Regions"
        return HandoffStatus(reason=f"{what} differ from preset '{preset.name}'", fix="preset", preset=preset)

    def _false_objects(self) -> list:
        """
        Get the things in the loaded videos that are known to be mistaken for vehicles.

        They depend on the videos only, not on the regions and start points.
        """
        return next((preset.false_objects for preset in self.shipped_presets + self.user_presets
                     if preset.false_objects and preset.matches(self._video_paths())), [])

    def _has_rois_of(self, preset: Preset) -> bool:
        return preset.rois[:len(self.panels)] == [panel.roi for panel in self.panels]

    def _is_applied(self, preset: Preset) -> bool:
        """Whether the regions and the synchronization are those of a preset."""
        if len(preset.rois) < len(self.panels) or not self._has_rois_of(preset):
            return False
        try:
            offsets = [panel.start_frame - timestamp_to_frame(start, panel.fps)
                       for start, panel in zip(preset.start_times, self.panels)]
        except ValueError:
            return False
        return max(offsets) - min(offsets) <= START_TOLERANCE_FRAMES

    def _fix_handoff(self) -> None:
        """Do what cross-camera IDs need."""
        status = self._handoff_status()
        if status.fix == "options":
            for box in self.option_boxes:
                box.setChecked(True)
        elif status.fix == "preset":
            self._select_preset(status.preset.name)
            self.apply_preset(status.preset)

    # ---------------------------------------------------------------- detector

    def _load_detector_async(self) -> None:
        """Load YOLO detector asynchronously."""
        self.detector_label.setText("Detector: loading…")
        set_property(self.detector_label, "tone", "muted")
        reid_model_path = None
        if self.config.handoff_enabled:
            if Path(self.config.handoff_reid_model).is_file():
                reid_model_path = self.config.handoff_reid_model
            else:
                logger.warning(f"Cross-camera IDs are off, model not found: {self.config.handoff_reid_model}")
        self.detector_loader = DetectorLoaderWorker(
            model_path=self.config.model_path,
            conf_threshold=self.config.model_conf_threshold,
            iou_threshold=self.config.model_iou_threshold,
            tracker_config_path=self.config.model_tracker_config,
            classes=self.config.model_classes,
            image_size=self.config.model_image_size,
            reid_model_path=reid_model_path
        )
        self.detector_loader.detector_loaded.connect(self._on_detector_loaded)
        self.detector_loader.error.connect(self._on_detector_error)
        self.detector_loader.start()

    def _on_detector_loaded(self, detector: ObjectDetector) -> None:
        """Handle detector loaded signal."""
        self._release_detector_loader()
        self.detector = detector
        if detector.device == 'cpu':
            self.detector_label.setText("Detector: ready, slow (no GPU)")
            self.detector_label.setToolTip("CUDA is not available, see Installation in README.md")
            set_property(self.detector_label, "tone", "warning")
        else:
            self.detector_label.setText("Detector: ready (GPU)")
            set_property(self.detector_label, "tone", "good")
        self._refresh()

    def _on_detector_error(self, error_msg: str) -> None:
        """Handle detector loading error."""
        self._release_detector_loader()
        self.detector_label.setText("Detector: failed")
        self.detector_label.setToolTip(error_msg)
        set_property(self.detector_label, "tone", "bad")
        self._show_message(error_msg)
        self._refresh()

    def _release_detector_loader(self) -> None:
        self.detector_loader.wait(5000)
        self.detector_loader = None

    # ------------------------------------------------------------------ videos

    def _video_paths(self) -> List[str]:
        return [panel.video_path or "" for panel in self.panels]

    def open_videos(self) -> None:
        """Let the user choose the videos of several cameras."""
        patterns = " ".join(f"*{extension}" for extension in self.config.video_supported_formats)
        folder = next((str(Path(path).parent) for path in self._video_paths() if path), "")
        paths, _ = QFileDialog.getOpenFileNames(self, "Open videos", folder, f"Video Files ({patterns})")
        self.load_videos(paths)

    def load_videos(self, paths: List[str]) -> None:
        """
        Load videos into the panels.

        A file goes to the camera that its name contains, the others fill the
        remaining cameras in order, empty ones first.
        """
        if self.is_processing:
            return
        targets: Dict[int, str] = {}
        rest = []
        for path in paths:
            stem = Path(path).stem.lower().replace("center", "centre")
            index = next((i for i, panel in enumerate(self.panels) if panel.name.lower() in stem), None)
            if index is None or index in targets:
                rest.append(path)
            else:
                targets[index] = path
        free = [i for i in range(len(self.panels)) if i not in targets]
        free.sort(key=lambda i: self.panels[i].has_video)
        targets.update(zip(free, rest))
        for index, path in targets.items():
            self.panels[index].load_video(path)
        if len(rest) > len(free):
            self._show_message(f"Only {len(self.panels)} videos can be used, the others were left out")

    def _on_files_dropped(self, panel: SourceVideoPanel, paths: List[str]) -> None:
        """One file goes to the panel it was dropped on, several are distributed."""
        if len(paths) == 1:
            panel.load_video(paths[0])
        else:
            self.load_videos(paths)

    # ----------------------------------------------------------------- presets

    def _load_presets(self) -> None:
        """Load all presets. One broken file does not hide the other."""
        for name, load in (("shipped_presets", load_shipped_presets), ("user_presets", load_user_presets)):
            try:
                setattr(self, name, load())
            except ConfigError as e:
                logger.error(str(e))
                self._show_message(str(e))
        self.preset_box.blockSignals(True)
        self.preset_box.clear()
        for preset in self.shipped_presets + self.user_presets:
            self.preset_box.addItem(preset.name, preset)
        self.preset_box.blockSignals(False)

    def _selected_preset(self) -> Optional[Preset]:
        return self.preset_box.currentData()

    def _select_preset(self, name: str) -> None:
        self.preset_box.setCurrentIndex(self.preset_box.findText(name, Qt.MatchExactly | Qt.MatchCaseSensitive))

    def _suggest_preset(self) -> None:
        """Select the preset made for the loaded videos."""
        try:
            preset = choose_preset(self.shipped_presets + self.user_presets, self._video_paths())
        except ConfigError:
            return
        self._select_preset(preset.name)
        if preset.matches(self._video_paths()):
            self._show_message(f"Preset '{preset.name}' was made for these videos. Click Apply to use it.")

    def apply_selected_preset(self) -> None:
        """Apply the preset chosen in the list."""
        preset = self._selected_preset()
        if preset is not None:
            self.apply_preset(preset)

    def apply_preset(self, preset: Preset) -> None:
        """Use the regions and start points of a preset."""
        if len(preset.rois) < len(self.panels):
            self._show_message(f"Preset '{preset.name}' has only {len(preset.rois)} cameras")
            return
        try:
            starts = [timestamp_to_frame(start, panel.fps)
                      for start, panel in zip(preset.start_times, self.panels)]
        except ValueError as e:
            self._show_message(f"Preset '{preset.name}': {e}")
            return
        for panel, roi, start in zip(self.panels, preset.rois, starts):
            panel.crop_rectangle.set_rectangle_dimensions(*roi)
            panel.set_start(start)
        self._show_shared(0)
        short = [panel.name.lower() for panel, start in zip(self.panels, starts) if panel.start_frame != start]
        if short:
            self._show_message(f"Preset '{preset.name}' starts after the end of: {', '.join(short)}")
        else:
            self._show_message(f"Preset '{preset.name}' applied")
        logger.info(f"Preset '{preset.name}' applied")

    def save_preset(self) -> None:
        """Save the current regions and start points under a name."""
        name, accepted = QInputDialog.getText(self, "Save preset", "Name of the preset:")
        name = name.strip()
        if not accepted or not name:
            return
        if any(preset.name == name for preset in self.shipped_presets):
            QMessageBox.warning(self, "Save preset",
                                f"'{name}' is a preset of config/roi_presets.yaml. Please choose another name.")
            return
        if any(preset.name == name for preset in self.user_presets) and QMessageBox.question(
                self, "Save preset", f"Replace the preset '{name}'?") != QMessageBox.Yes:
            return
        # Routes stay valid only if they are valid for the current settings
        current = next((preset for preset in self.shipped_presets + self.user_presets
                        if preset.handoff and preset.matches(self._video_paths())
                        and self._is_applied(preset)), None)
        try:
            save_user_preset(Preset(
                name=name,
                rois=[panel.roi for panel in self.panels],
                start_times=[frame_to_timestamp(panel.start_frame, panel.fps) for panel in self.panels],
                videos=[Path(path).stem.lower() for path in self._video_paths()],
                handoff=current.handoff if current else []
            ))
        except ConfigError as e:
            QMessageBox.critical(self, "Save preset", str(e))
            return
        self._load_presets()
        self._select_preset(name)
        self._refresh()
        self._show_message(f"Preset '{name}' saved")

    # ---------------------------------------------------------------- playback

    def _pause_all(self, except_panel: Optional[QWidget] = None) -> None:
        """Pause everything that plays, except one panel."""
        self.shared_clock.stop()
        self.shared_transport.set_playing(False)
        for panel in (*self.panels, self.result_panel):
            if panel is not except_panel:
                panel.pause()

    def _show_shared(self, position: int) -> None:
        """Show all cameras at the same time after their start points."""
        if not all(panel.has_video for panel in self.panels):
            return
        self.shared_position = max(0, min(position, self.shared_transport.slider.maximum()))
        for panel in self.panels:
            panel.pause()
            panel.show_at(panel.start_frame + self.shared_position)
        self.shared_transport.set_position(self.shared_position)

    def _step_shared(self, count: int) -> None:
        self._pause_all()
        self._show_shared(self.shared_position + count)

    def _toggle_shared_playback(self) -> None:
        """Play or pause all cameras together."""
        if self.shared_clock.running:
            self._pause_all()
            return
        self._pause_all()
        at_end = self.shared_position >= self.shared_transport.slider.maximum()
        self._show_shared(0 if at_end else self.shared_position)
        self.shared_clock.start(self.panels[0].fps)
        self.shared_transport.set_playing(True)

    def _on_shared_tick(self, count: int) -> None:
        count = min(count, self.shared_transport.slider.maximum() - self.shared_position)
        # A list, so that every camera advances even if one has ended
        if count <= 0 or not all([panel.advance(count) for panel in self.panels]):
            self._pause_all()
            return
        self.shared_position += count
        self.shared_transport.set_position(self.shared_position)

    def keyPressEvent(self, event) -> None:
        """Keyboard control. Keys arrive here if no input field uses them."""
        on_setup = self.tabs.currentIndex() == 0
        transport = self.shared_transport if on_setup else self.result_panel.transport
        ready = transport.isEnabled() and not (on_setup and self.is_processing)
        step = 10 if event.modifiers() & Qt.ShiftModifier else 1
        if event.key() == Qt.Key_O and event.modifiers() == Qt.ControlModifier:
            if not self.is_processing:
                self.open_videos()
        elif event.key() == Qt.Key_Space and ready:
            transport.play_clicked.emit()
        elif event.key() == Qt.Key_Left and ready:
            transport.step_requested.emit(-step)
        elif event.key() == Qt.Key_Right and ready:
            transport.step_requested.emit(step)
        elif event.key() == Qt.Key_Home and ready:
            transport.home_clicked.emit()
        else:
            super().keyPressEvent(event)

    # -------------------------------------------------------------- processing

    def _on_process_clicked(self) -> None:
        if self.is_processing:
            self._cancel_processing()
        else:
            self.process_videos()

    def _open_captures(self) -> List[cv2.VideoCapture]:
        """Open the videos a second time, so processing and playback share nothing."""
        caps: List[cv2.VideoCapture] = []
        for panel in self.panels:
            cap = cv2.VideoCapture(panel.video_path)
            caps.append(cap)
            if not cap.isOpened():
                for opened in caps:
                    opened.release()
                raise ProcessingError(f"Failed to open video for processing: {panel.video_path}")
        return caps

    def _new_output_path(self) -> Path:
        """Get a file name that no earlier result has."""
        name = Path(self.config.processing_output_filename)
        folder = Path(self.config.processing_output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{name.stem}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
        path, number = folder / f"{stem}{name.suffix}", 2
        while path.exists():
            path, number = folder / f"{stem}_{number}{name.suffix}", number + 1
        return path

    def process_videos(self) -> None:
        """Process videos with selected options."""
        if self.is_processing or self._missing():
            return
        self._pause_all()
        caps: List[cv2.VideoCapture] = []
        try:
            start_frames = [panel.start_frame for panel in self.panels]
            rois = [panel.roi for panel in self.panels]

            # The output has the size of the composite, so that nothing is stretched
            normalize = self.normalize_checkbox.isChecked()
            stack = self.stack_checkbox.isChecked()
            height = max(100, min(self.config.ui_main_height, *(roi[3] for roi in rois)))
            widths = [roi[2] for roi in rois]
            if normalize:
                widths = VideoProcessor.normalized_widths(rois, height)
            output_size = (max(100, sum(widths) if stack else widths[0]), height)

            caps = self._open_captures()
            input_fps = caps[0].get(cv2.CAP_PROP_FPS)
            if input_fps and input_fps > 0:
                # 29.97 has to become 30, int() would slow the result down to 29
                self.output_fps = max(1, round(input_fps))
            else:
                self.output_fps = self.config.processing_output_fps
                logger.warning(f"Failed to detect FPS, using default: {self.output_fps}")

            available = min(panel.total_frames - panel.start_frame for panel in self.panels)
            detector = self.detector if self.yolo_checkbox.isChecked() else None
            status = self._handoff_status()
            routes = status.routes if detector is not None else []
            logger.info("Cross-camera IDs: " + ("on" if routes else f"off ({status.reason})"))

            output_path = self._new_output_path()
            self.result_panel.begin_stream(
                output_size, min(available, self.config.processing_max_frames), self.output_fps)
            self._reset_handoffs(bool(routes), detector is not None)

            # The worker releases the captures when it ends
            self.worker = ProcessingWorker(
                caps=caps,
                start_frames=start_frames,
                rois=rois,
                output_path=str(output_path),
                output_size=output_size,
                normalize=normalize,
                stack=stack,
                detector=detector,
                max_frames=self.config.processing_max_frames,
                source_width=self.roi_size[0],
                source_height=self.roi_size[1],
                output_fps=self.output_fps,
                output_codec=self.config.processing_output_codec,
                routes=routes,
                false_objects=self._false_objects()
            )
            self.worker.progress_updated.connect(self._on_progress_updated)
            self.worker.frame_processed.connect(self.result_panel.view.show_frame)
            self.worker.handoffs_found.connect(self._on_handoffs_found)
            self.worker.finished.connect(self._on_processing_finished)
            self.worker.cancelled.connect(self._on_processing_cancelled)
            self.worker.error.connect(self._on_processing_error)

            self.output_path = output_path
            self.output_label.setText(f"Writing {output_path}")
            self._speed.clear()
            self.progress_bar.setRange(0, 0)  # busy until the first frame is done
            self.progress_label.setText("Starting…")
            self.progress_bar.show()
            self.progress_label.show()
            self.ready_label.setText("Processing")
            set_property(self.ready_label, "tone", "muted")
            self._style_process_button("Cancel", "")
            self.process_button.setEnabled(True)
            self.tabs.setCurrentIndex(1)
            self._refresh()
            self.worker.start()
            logger.info("Video processing started")

        except Exception as e:
            logger.error(f"Processing error: {e}", exc_info=True)
            for cap in caps:
                cap.release()
            self._end_run()
            QMessageBox.critical(self, "Processing Error", str(e))

    def _on_progress_updated(self, current: int, total: int) -> None:
        """Show progress, speed and remaining time."""
        now = time.perf_counter()
        if self._speed and now - self._speed[-1][0] < PROGRESS_INTERVAL and current < total:
            return
        self._speed.append((now, current))
        self.result_panel.transport.set_position(current - 1)
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(current)
        text = f"{current:,} of {total:,} frames"
        first_time, first_frame = self._speed[0]
        if now - first_time >= 1:
            speed = (current - first_frame) / (now - first_time)
            if speed > 0:
                left = round((total - current) / speed)
                text += f"\n{speed:.0f} frames/s, {left // 60}:{left % 60:02} left"
        self.progress_label.setText(text)

    def _cancel_processing(self) -> None:
        """Cancel ongoing processing."""
        self.progress_label.setText("Cancelling…")
        # The controls come back in _on_processing_cancelled, once the worker has stopped
        self.process_button.setEnabled(False)
        self.worker.cancel()

    def _end_run(self) -> None:
        """Forget the worker, which has reported its end, and unlock the controls."""
        if self.worker is not None:
            self.worker.wait(5000)
        self.worker = None
        self.progress_bar.hide()
        self.progress_label.hide()
        self._refresh()

    def _on_processing_finished(self, output_path: str) -> None:
        """Handle processing completion."""
        self._end_run()
        self._load_result(output_path, "")

    def _on_processing_cancelled(self) -> None:
        """Handle the end of a cancelled run. What was finished can still be watched."""
        output_path = str(self.output_path)
        self._end_run()
        self._show_message("Processing cancelled")
        self._load_result(output_path, " (cancelled, incomplete)")

    def _on_processing_error(self, error_msg: str) -> None:
        """Handle processing error."""
        self.output_path = None
        self.output_label.setText("Processing failed")
        self._end_run()
        QMessageBox.critical(self, "Processing Error", error_msg)

    # ------------------------------------------------------------------ result

    def _load_result(self, output_path: str, note: str) -> None:
        """Open the output for playback."""
        self.result_loader = ResultLoaderWorker(output_path, self.output_fps)
        self.result_loader.result_loaded.connect(
            lambda cap, total, fps: self._on_result_loaded(cap, total, fps, note))
        self.result_loader.error.connect(self._on_result_error)
        self.result_loader.start()
        self._refresh()

    def _on_result_loaded(self, cap, total_frames: int, fps: float, note: str) -> None:
        """Show the finished output."""
        self._release_result_loader()
        if total_frames <= 0:
            cap.release()
            self._on_no_result("No frames were processed")
            return
        self.result_panel.set_video(cap, total_frames, fps)
        self.output_label.setText(f"{self.output_path}{note}")
        if not note:
            self._show_message(f"Finished: {total_frames:,} frames processed")
        self._refresh()

    def _on_result_error(self, error_msg: str) -> None:
        """Handle result loading error."""
        self._release_result_loader()
        self._on_no_result(error_msg)

    def _on_no_result(self, reason: str) -> None:
        self.output_path = None
        self.output_label.setText(reason)
        self._refresh()

    def _release_result_loader(self) -> None:
        self.result_loader.wait(2000)
        self.result_loader = None

    def _open_output_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_path.resolve().parent)))

    def _save_output_copy(self) -> None:
        """Copy the result to a place the user chooses."""
        target, _ = QFileDialog.getSaveFileName(
            self, "Save copy as", self.output_path.name, f"Video (*{self.output_path.suffix})")
        if not target:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        error = ""
        try:
            shutil.copyfile(self.output_path, target)
        except (OSError, shutil.SameFileError) as e:
            error = str(e)
        finally:
            QApplication.restoreOverrideCursor()
        if error:
            QMessageBox.critical(self, "Save copy as", error)
        else:
            self._show_message(f"Saved {target}")

    def _reset_handoffs(self, active: bool, detecting: bool) -> None:
        """Empty the list of vehicles that changed camera."""
        self._handoff_rows.clear()
        self.handoff_table.setRowCount(0)
        self.handoff_title.setText("Vehicles that changed camera")
        self.handoff_table.setVisible(active)
        self.handoff_hint.setVisible(not active)
        self.handoff_hint.setText("Cross-camera IDs were off in this run." if detecting
                                  else "Vehicle detection was off in this run.")

    def _on_handoffs_found(self, links: list) -> None:
        """List vehicles that were recognized in another camera."""
        for route, vehicle_id, frame, source_track in links:
            row = self._handoff_rows.get(source_track)
            if row is None:
                row = self.handoff_table.rowCount()
                self.handoff_table.insertRow(row)
                self._handoff_rows[source_track] = row
            # Otherwise a later vehicle fitted better and took the ID over
            texts = (frame_to_timestamp(frame, self.output_fps), str(vehicle_id), route.replace("-", " → "))
            for column, text in enumerate(texts):
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, frame)
                self.handoff_table.setItem(row, column, item)
        self.handoff_title.setText(f"Vehicles that changed camera ({self.handoff_table.rowCount()})")

    def _show_selected_handoff(self) -> None:
        """Go to the moment at which the selected vehicle was recognized."""
        items = self.handoff_table.selectedItems()
        if items and self.result_panel.has_video:
            self.result_panel.pause()
            self.result_panel.show_at(items[0].data(Qt.UserRole))

    # ------------------------------------------------------------------- close

    def closeEvent(self, event) -> None:
        """Handle window close event with proper cleanup."""
        if self.is_processing and QMessageBox.question(
                self, "Quit", "Processing is still running. Stop it and quit?") != QMessageBox.Yes:
            event.ignore()
            return

        self._pause_all()
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait(5000)
        for loader in (self.detector_loader, self.result_loader, *(panel.video_loader for panel in self.panels)):
            if loader is not None and not loader.wait(5000):
                loader.terminate()
                loader.wait(2000)
        for panel in (*self.panels, self.result_panel):
            panel.release()
        logger.info("Application closed")
        event.accept()
