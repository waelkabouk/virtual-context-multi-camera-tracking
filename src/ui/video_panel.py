"""Video panel UI components."""

from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np
from PyQt5.QtCore import QRect, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter
from PyQt5.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget
)
from ..utils.constants import DEFAULT_FPS
from ..utils.logger import setup_logger
from .crop_rectangle import CropRectangle
from .theme import BACKGROUND, MUTED, set_property
from .transport import PlaybackClock, TimeEdit, Transport
from .workers.video_loader import VideoLoaderWorker

logger = setup_logger()


class VideoView(QWidget):
    """Shows frames in any size, always with the same aspect ratio."""

    def __init__(self, width: int, height: int, placeholder: str = ""):
        """
        Initialize the view.

        Args:
            width: Width of the picture, only the ratio to the height matters
            height: Height of the picture
            placeholder: Text shown while there is no picture
        """
        super().__init__()
        self._size = (width, height)
        self._frame: Optional[np.ndarray] = None
        self._image: Optional[QImage] = None
        self.placeholder = placeholder
        self.overlay: Optional[CropRectangle] = None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(240, 100)

    def sizeHint(self) -> QSize:
        """Preferred size."""
        return QSize(*self._size)

    def set_picture_size(self, width: int, height: int) -> None:
        """Change the aspect ratio."""
        self._size = (width, height)
        self._image = None
        self.update()

    def picture_rect(self) -> QRect:
        """Largest centered area with the aspect ratio of the picture."""
        width, height = self._size
        scale = min(self.width() / width, self.height() / height)
        w, h = max(1, int(width * scale)), max(1, int(height * scale))
        return QRect((self.width() - w) // 2, (self.height() - h) // 2, w, h)

    def show_frame(self, frame: Optional[np.ndarray]) -> None:
        """Show a BGR frame, or the placeholder if it is None."""
        self._frame = frame
        self._image = None
        self.update()

    def resizeEvent(self, event) -> None:
        """Keep the overlay on the picture."""
        self._image = None
        if self.overlay is not None:
            self.overlay.setGeometry(self.picture_rect())

    def paintEvent(self, event) -> None:
        """Draw the current frame."""
        painter = QPainter(self)
        target = self.picture_rect()
        if self._frame is None:
            painter.fillRect(target, QColor(BACKGROUND))
            painter.setPen(QColor(MUTED))
            painter.drawText(target, Qt.AlignCenter | Qt.TextWordWrap, self.placeholder)
            return
        if self._image is None:
            ratio = self.devicePixelRatioF()
            size = (max(1, round(target.width() * ratio)), max(1, round(target.height() * ratio)))
            pixels = np.ascontiguousarray(cv2.resize(self._frame, size))
            self._image = QImage(
                pixels.data, size[0], size[1], pixels.strides[0], QImage.Format_BGR888).copy()
        painter.drawImage(target, self._image)


class VideoPanel(QFrame):
    """Base video panel with playback controls."""

    playback_started = pyqtSignal()

    def __init__(self, width: int, height: int, placeholder: str, compact: bool, home_tooltip: str):
        """
        Initialize video panel.

        Args:
            width: Picture width
            height: Picture height
            placeholder: Text shown without a video
            compact: Put the slider in a row of its own
            home_tooltip: What the first transport button does
        """
        super().__init__()
        self.setObjectName("card")
        self.cap: Optional[cv2.VideoCapture] = None
        self.current_frame = 0
        self.total_frames = 0
        self.fps = float(DEFAULT_FPS)
        self._next_frame = 0  # the one that the capture reads next

        self.view = VideoView(width, height, placeholder)
        self.transport = Transport(compact, home_tooltip)
        self.transport.setEnabled(False)
        self.clock = PlaybackClock(self)
        self.clock.tick.connect(self._on_tick)
        self.transport.seek_requested.connect(self.show_at)
        self.transport.step_requested.connect(self.step)
        self.transport.play_clicked.connect(self.toggle_playback)
        self.transport.home_clicked.connect(self.go_home)

        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(10, 8, 10, 10)
        self.layout_.setSpacing(6)

    @property
    def has_video(self) -> bool:
        """Whether a video is loaded."""
        return self.cap is not None

    def set_video(self, cap: cv2.VideoCapture, total_frames: int, fps: float) -> None:
        """Take over an opened video and show its first frame."""
        self.release()
        self.cap = cap
        self.total_frames = total_frames
        self.fps = fps
        self._next_frame = -1
        self.transport.set_total(total_frames, fps)
        self.transport.setEnabled(True)
        self.show_at(0)

    def release(self) -> None:
        """Stop playback and close the video. The last picture stays visible."""
        self.pause()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.transport.setEnabled(False)

    def show_at(self, frame: int) -> None:
        """Go to a frame."""
        if self.cap is None:
            return
        frame = max(0, min(frame, self.total_frames - 1))
        if frame != self._next_frame:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = self.cap.read()
        self._next_frame = frame + 1 if ok else -1
        self.current_frame = frame
        if ok:
            self.view.show_frame(image)
        self.transport.set_position(frame)

    def advance(self, count: int = 1) -> bool:
        """
        Go some frames forward without seeking, which is much faster.

        Returns:
            False at the end of the video
        """
        if self.cap is None:
            return False
        if self._next_frame != self.current_frame + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame + 1)
        for _ in range(count - 1):
            self.cap.grab()
        ok, image = self.cap.read()
        if not ok:
            self._next_frame = -1
            return False
        self.current_frame += count
        self._next_frame = self.current_frame + 1
        self.view.show_frame(image)
        self.transport.set_position(self.current_frame)
        return True

    def step(self, count: int) -> None:
        """Pause and move by some frames."""
        self.pause()
        self.show_at(self.current_frame + count)

    def go_home(self) -> None:
        """Go to the beginning."""
        self.show_at(0)

    def toggle_playback(self) -> None:
        """Play or pause."""
        if self.clock.running:
            self.pause()
        elif self.cap is not None:
            if self.current_frame >= self.total_frames - 1:
                self.go_home()
            self.playback_started.emit()
            self.clock.start(self.fps)
            self.transport.set_playing(True)

    def pause(self) -> None:
        """Pause playback."""
        self.clock.stop()
        self.transport.set_playing(False)

    def _on_tick(self, count: int) -> None:
        if not self.advance(count):
            self.pause()


class SourceVideoPanel(VideoPanel):
    """One camera: video, region of interest and start point."""

    changed = pyqtSignal()                 # video, ROI or start point
    message = pyqtSignal(str)
    files_dropped = pyqtSignal(object, list)  # panel, paths

    def __init__(self, name: str, width: int, height: int, formats: List[str]):
        """
        Initialize source video panel.

        Args:
            name: Camera name
            width: Width of the ROI coordinate system
            height: Height of the ROI coordinate system
            formats: Supported file extensions
        """
        super().__init__(width, height, f"Drop the {name.lower()} video here\nor click Open", True,
                         "Go to the start point")
        self.name = name
        self.formats = [extension.lower() for extension in formats]
        self.video_path: Optional[str] = None
        self.start_frame = 0
        self.frame_height = 0
        self.video_loader: Optional[VideoLoaderWorker] = None
        self.setAcceptDrops(True)

        title = QLabel(name)
        title.setObjectName("title")
        self.file_label = QLabel("No video")
        self.file_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        set_property(self.file_label, "tone", "muted")
        self.open_button = QPushButton("Open…")
        self.open_button.setFocusPolicy(Qt.TabFocus)
        self.open_button.clicked.connect(self.open_video)
        header = QHBoxLayout()
        header.addWidget(title)
        header.addWidget(self.file_label, 1)
        header.addWidget(self.open_button)

        self.crop_rectangle = CropRectangle(self.view, width, height)
        self.crop_rectangle.hide()
        self.view.overlay = self.crop_rectangle
        self.crop_rectangle.roi_changed.connect(self.changed)

        self.start_edit = TimeEdit("Processing begins here. Type mm:ss.sss and press Enter to change it.")
        self.start_edit.time_entered.connect(self._on_start_entered)
        self.start_button = QPushButton("Set start here")
        self.start_button.setToolTip("Begin processing this camera at the frame shown above")
        self.start_button.clicked.connect(lambda: self.set_start(self.current_frame))
        self.reset_button = QPushButton("Reset region")
        self.reset_button.setToolTip("Select the full frame")
        self.reset_button.clicked.connect(self.crop_rectangle.reset)
        self.setup_row = QWidget()
        self.setup_row.setEnabled(False)
        row = QHBoxLayout(self.setup_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Start"))
        row.addWidget(self.start_edit)
        row.addWidget(self.start_button)
        row.addStretch()
        row.addWidget(self.reset_button)
        for button in (self.start_button, self.reset_button):
            button.setFocusPolicy(Qt.TabFocus)

        self.layout_.addLayout(header)
        self.layout_.addWidget(self.view, 1)
        self.layout_.addWidget(self.transport)
        self.layout_.addWidget(self.setup_row)

    @property
    def is_loading(self) -> bool:
        """Whether a video is being opened."""
        return self.video_loader is not None

    @property
    def roi(self) -> Tuple[int, int, int, int]:
        """Region of interest (x, y, width, height)."""
        return self.crop_rectangle.get_rectangle_dimensions()

    def set_start(self, frame: int) -> None:
        """Set the first frame that will be processed."""
        self.start_frame = max(0, min(frame, self.total_frames - 1))
        self.start_edit.show_frame(self.start_frame, self.fps)
        self.changed.emit()

    def _on_start_entered(self, frame: int) -> None:
        self.set_start(frame)
        self.go_home()

    def go_home(self) -> None:
        """Go to the start point."""
        self.show_at(self.start_frame)

    def open_video(self) -> None:
        """Let the user choose a video file."""
        patterns = " ".join(f"*{extension}" for extension in self.formats)
        path, _ = QFileDialog.getOpenFileName(
            self, f"Open {self.name.lower()} video", str(Path(self.video_path or "").parent),
            f"Video Files ({patterns})")
        if path:
            self.load_video(path)

    def load_video(self, path: str) -> None:
        """Load a video file in the background."""
        if self.video_loader is not None:
            self.message.emit(f"{self.name}: a video is already being loaded")
            return
        self.open_button.setEnabled(False)
        self._show_file(f"Loading {Path(path).name}…", "muted", path)
        self.video_loader = VideoLoaderWorker(path)
        self.video_loader.video_loaded.connect(self._on_video_loaded)
        self.video_loader.error.connect(self._on_video_error)
        self.video_loader.start()
        self.changed.emit()

    def _show_file(self, text: str, tone: str, tooltip: str) -> None:
        self.file_label.setText(text)
        self.file_label.setToolTip(tooltip)
        set_property(self.file_label, "tone", tone)

    def _end_loading(self) -> None:
        self.video_loader.wait(2000)
        self.video_loader = None
        self.open_button.setEnabled(True)

    def _on_video_loaded(self, cap, total_frames: int, fps: float, path: str) -> None:
        """Show a loaded video."""
        self._end_loading()
        self.video_path = path
        self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.set_video(cap, total_frames, fps)
        self._show_file(Path(path).name, "muted", path)
        self.crop_rectangle.show()
        self.setup_row.setEnabled(True)
        self.set_start(0)  # the start point of the previous video means nothing here

    def _on_video_error(self, error_msg: str) -> None:
        """Report a video that cannot be opened. A video loaded before stays."""
        self._end_loading()
        if self.has_video:
            self._show_file(Path(self.video_path).name, "muted", self.video_path)
        else:
            self._show_file("Could not be opened", "bad", error_msg)
        self.message.emit(f"{self.name}: {error_msg}")
        self.changed.emit()

    def _dropped_videos(self, event) -> List[str]:
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        return [path for path in paths if Path(path).suffix.lower() in self.formats]

    def dragEnterEvent(self, event) -> None:
        """Accept video files."""
        if self._dropped_videos(event):
            event.acceptProposedAction()
            set_property(self, "dropTarget", True)

    def dragLeaveEvent(self, event) -> None:
        """Remove the highlight."""
        set_property(self, "dropTarget", False)

    def dropEvent(self, event) -> None:
        """Load the dropped videos."""
        set_property(self, "dropTarget", False)
        event.acceptProposedAction()
        self.files_dropped.emit(self, self._dropped_videos(event))


class ResultVideoPanel(VideoPanel):
    """Shows the output while it is made and plays it afterwards."""

    def __init__(self, width: int, height: int):
        """
        Initialize result video panel.

        Args:
            width: Picture width
            height: Picture height
        """
        super().__init__(width, height, "Process the videos to see the result here", False,
                         "Go to the beginning")
        self.layout_.addWidget(self.view, 1)
        self.layout_.addWidget(self.transport)

    def begin_stream(self, size: Tuple[int, int], total_frames: int, fps: float) -> None:
        """Prepare for showing frames while they are processed."""
        self.release()
        self.view.set_picture_size(*size)
        self.view.show_frame(None)
        self.current_frame = 0
        self.transport.set_total(total_frames, fps)
        self.transport.set_position(0)
