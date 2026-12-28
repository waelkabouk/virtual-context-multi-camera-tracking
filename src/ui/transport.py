"""Playback controls shared by the source videos, the common timeline and the result."""

from typing import Optional
from PyQt5.QtCore import QElapsedTimer, QObject, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSlider, QVBoxLayout, QWidget
)
from ..utils.constants import DEFAULT_FPS
from ..utils.timecode import frame_to_timestamp, timestamp_to_frame
from .theme import media_icon, set_property

SEEK_DELAY_MS = 30     # moves of the slider within this time become one seek
MAX_FRAMES_PER_TICK = 4  # when decoding cannot keep up, playback slows down instead of stalling


class PlaybackClock(QObject):
    """Tells how many frames are due while a video plays."""

    tick = pyqtSignal(int)

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self._on_timeout)
        self._elapsed = QElapsedTimer()
        self._fps = float(DEFAULT_FPS)
        self._sent = 0

    @property
    def running(self) -> bool:
        """Whether the clock runs."""
        return self._timer.isActive()

    def start(self, fps: float) -> None:
        """Start from now on."""
        self._fps = fps if fps > 0 else float(DEFAULT_FPS)
        self._sent = 0
        self._elapsed.start()
        self._timer.start(max(1, int(1000 / self._fps)))

    def stop(self) -> None:
        """Stop the clock."""
        self._timer.stop()

    def _on_timeout(self) -> None:
        due = int(self._elapsed.elapsed() * self._fps / 1000) - self._sent
        if due <= 0:
            return
        if due > MAX_FRAMES_PER_TICK:
            due = MAX_FRAMES_PER_TICK
            self._sent = 0
            self._elapsed.start()
        else:
            self._sent += due
        self.tick.emit(due)


class TimeEdit(QLineEdit):
    """Input for a time, which shows the current one while it is not being edited."""

    time_entered = pyqtSignal(int)  # frame

    def __init__(self, tooltip: str):
        super().__init__()
        self._frame = 0
        self._fps = float(DEFAULT_FPS)
        self._tooltip = tooltip
        self.setToolTip(tooltip)
        self.setFixedWidth(84)
        self.setFocusPolicy(Qt.ClickFocus | Qt.TabFocus)
        self.returnPressed.connect(self._on_return)
        self.editingFinished.connect(self._on_editing_finished)
        self.show_frame(0, self._fps)

    def show_frame(self, frame: int, fps: float) -> None:
        """Show the time of a frame, unless the user is typing."""
        self._frame, self._fps = frame, fps
        if not (self.hasFocus() and self.isModified()):
            self._reset()

    def _reset(self) -> None:
        self.setText(frame_to_timestamp(self._frame, self._fps))
        self.setToolTip(self._tooltip)
        set_property(self, "invalid", False)

    def _on_return(self) -> None:
        try:
            frame = timestamp_to_frame(self.text(), self._fps)
        except ValueError as e:
            self.setToolTip(str(e))
            set_property(self, "invalid", True)
            return
        self.setModified(False)
        self.time_entered.emit(frame)
        self._reset()  # the time may have been limited to the video

    def _on_editing_finished(self) -> None:
        if not self.hasFocus():
            self._reset()

    def keyPressEvent(self, event) -> None:
        """Escape discards the input."""
        if event.key() == Qt.Key_Escape:
            self._reset()
            self.clearFocus()
        else:
            super().keyPressEvent(event)


class Transport(QWidget):
    """Slider, play and step buttons and an editable time."""

    seek_requested = pyqtSignal(int)
    step_requested = pyqtSignal(int)
    play_clicked = pyqtSignal()
    home_clicked = pyqtSignal()

    def __init__(self, compact: bool = False, home_tooltip: str = "Go to the beginning"):
        """
        Initialize the controls.

        Args:
            compact: Put the slider in a row of its own
            home_tooltip: What the first button does
        """
        super().__init__()
        self.fps = float(DEFAULT_FPS)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.home_button = self._button("home", home_tooltip)
        self.back_button = self._button("back", "One frame back (Shift: ten)")
        self.play_button = self._button("play", "Play")
        self.forward_button = self._button("forward", "One frame forward (Shift: ten)")
        self.time_edit = TimeEdit("Current time. Type mm:ss.sss and press Enter to go there.")
        self.total_label = QLabel()
        set_property(self.total_label, "tone", "muted")

        buttons = QHBoxLayout()
        buttons.setSpacing(4)
        for button in (self.home_button, self.back_button, self.play_button, self.forward_button):
            buttons.addWidget(button)
        times = QHBoxLayout()
        times.setSpacing(4)
        times.addWidget(self.time_edit)
        times.addWidget(self.total_label)

        if compact:
            layout = QVBoxLayout(self)
            layout.addWidget(self.slider)
            row = QHBoxLayout()
            row.addLayout(buttons)
            row.addStretch()
            row.addLayout(times)
            layout.addLayout(row)
        else:
            layout = QHBoxLayout(self)
            layout.addLayout(buttons)
            layout.addWidget(self.slider, 1)
            layout.addLayout(times)
        layout.setContentsMargins(0, 0, 0, 0)

        self._seek_timer = QTimer(self)
        self._seek_timer.setSingleShot(True)
        self._seek_timer.setInterval(SEEK_DELAY_MS)
        self._seek_timer.timeout.connect(lambda: self.seek_requested.emit(self.slider.value()))
        self.slider.valueChanged.connect(self._on_slider_moved)
        self.time_edit.time_entered.connect(
            lambda frame: self.seek_requested.emit(min(frame, self.slider.maximum())))
        self.home_button.clicked.connect(lambda: self.home_clicked.emit())
        self.play_button.clicked.connect(lambda: self.play_clicked.emit())
        self.back_button.clicked.connect(lambda: self.step_requested.emit(-self._step_size()))
        self.forward_button.clicked.connect(lambda: self.step_requested.emit(self._step_size()))
        self.set_total(0, self.fps)

    @staticmethod
    def _button(icon: str, tooltip: str) -> QPushButton:
        button = QPushButton(media_icon(icon), "")
        button.setObjectName("icon")
        button.setIconSize(QSize(16, 16))
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        button.setFocusPolicy(Qt.TabFocus)
        return button

    @staticmethod
    def _step_size() -> int:
        return 10 if QApplication.keyboardModifiers() & Qt.ShiftModifier else 1

    def _on_slider_moved(self, frame: int) -> None:
        self.time_edit.show_frame(frame, self.fps)
        if not self._seek_timer.isActive():
            self._seek_timer.start()

    def set_total(self, total_frames: int, fps: float) -> None:
        """Set the length of the video."""
        self.fps = fps
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, total_frames - 1))
        self.slider.setPageStep(max(1, round(fps)))
        self.slider.blockSignals(False)
        self.total_label.setText(f"/ {frame_to_timestamp(total_frames, fps)}")
        self.time_edit.show_frame(self.slider.value(), fps)

    def set_position(self, frame: int) -> None:
        """Show a position without requesting a seek."""
        if self.slider.isSliderDown() or self._seek_timer.isActive():
            return  # the user is moving it
        self.slider.blockSignals(True)
        self.slider.setValue(frame)
        self.slider.blockSignals(False)
        self.time_edit.show_frame(self.slider.value(), self.fps)

    def set_playing(self, playing: bool) -> None:
        """Turn the play button into a pause button or back."""
        self.play_button.setIcon(media_icon("pause" if playing else "play"))
        self.play_button.setToolTip("Pause" if playing else "Play")
        self.play_button.setAccessibleName("Pause" if playing else "Play")
