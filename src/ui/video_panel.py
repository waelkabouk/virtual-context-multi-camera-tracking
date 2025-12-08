"""Video panel UI components."""

from typing import Optional, Deque
from collections import deque
import time
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QLabel, QSlider, QVBoxLayout, QHBoxLayout,
    QFileDialog, QFrame, QLineEdit, QPushButton
)
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap, QFont
from .crop_rectangle import CropRectangle
from ..utils.constants import DEFAULT_FPS
from ..utils.validators import validate_video_path
from ..utils.logger import setup_logger

logger = setup_logger()


class VideoPanel(QWidget):
    """Base video panel with playback controls."""
    
    def __init__(self, parent, index: int, width: int, height: int):
        """
        Initialize video panel.
        
        Args:
            parent: Parent widget
            index: Panel index
            width: Panel width
            height: Panel height
        """
        super().__init__()
        self.parent = parent
        self.index = index
        self.cap: Optional[cv2.VideoCapture] = None
        self.playing = False
        self.frame: Optional[np.ndarray] = None
        self.current_frame = 0
        self.total_frames = 0
        self.fps = DEFAULT_FPS
        self.width = width
        self.height = height
        self.x = 0
        self.y = 0
        self.current_pixmap: Optional[QPixmap] = None
        
        # FPS tracking
        self.frame_times: Deque[float] = deque(maxlen=30)  # Track last 30 frames
        self.current_fps: float = 0.0
        self.last_frame_time: Optional[float] = None
        
        self._setup_ui()
        self._connect_signals()
    
    def _setup_ui(self) -> None:
        """Set up UI components."""
        self.layout = QVBoxLayout(self)
        
        # Image label with FPS overlay
        self.image_label = QLabel(self)
        self.image_label.setFrameShape(QFrame.Box)
        self.image_label.setStyleSheet("background-color: #34495e;")
        self.layout.addWidget(self.image_label)
        
        # FPS label overlay
        self.fps_label = QLabel(self.image_label)
        self.fps_label.setStyleSheet(
            "background-color: rgba(0, 0, 0, 150); "
            "color: #00ff00; "
            "padding: 4px 8px; "
            "border-radius: 4px;"
        )
        font = QFont("Arial", 12, QFont.Bold)
        self.fps_label.setFont(font)
        self.fps_label.setText("FPS: --")
        self.fps_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.fps_label.move(10, 10)
        self.fps_label.hide()
        
        # Controls
        self.controls_layout = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.pause_button = QPushButton("Pause")
        self.stop_button = QPushButton("Stop")
        
        self.controls_layout.addWidget(self.play_button)
        self.controls_layout.addWidget(self.pause_button)
        self.controls_layout.addWidget(self.stop_button)
        self.layout.addLayout(self.controls_layout)
        
        # Slider
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 100)
        self.layout.addWidget(self.slider)
        
        # Time label
        self.time_label = QLabel("00:00.000 / 00:00.000")
        self.layout.addWidget(self.time_label)
        
        # Seek input
        self.seek_layout = QHBoxLayout()
        self.seek_input = QLineEdit()
        self.seek_input.setPlaceholderText("mm:ss.sss")
        self.seek_layout.addWidget(self.seek_input)
        self.seek_button = QPushButton("Seek")
        self.seek_layout.addWidget(self.seek_button)
        self.layout.addLayout(self.seek_layout)
    
    def _connect_signals(self) -> None:
        """Connect signals and slots."""
        self.play_button.clicked.connect(self.play_video)
        self.pause_button.clicked.connect(self.pause_video)
        self.stop_button.clicked.connect(self.stop_video)
        self.slider.valueChanged.connect(self.seek_video)
        self.seek_button.clicked.connect(lambda: self.seek_to_timestamp())
    
    def update_dimensions(self) -> None:
        """Update dimensions from crop rectangle (if available)."""
        if hasattr(self, 'crop_rectangle'):
            x, y, width, height = self.crop_rectangle.get_rectangle_dimensions()
            self.x = x
            self.y = y
            self.width = width
            self.height = height
    
    def show_preview(self) -> None:
        """Show preview frame."""
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # Reset FPS for preview
                self.frame_times.clear()
                self.current_fps = 0.0
                self.last_frame_time = None
                self.show_frame_on_label(frame)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
    
    def play_video(self) -> None:
        """Start video playback."""
        if self.cap is not None and not self.playing:
            self.playing = True
            # Reset FPS tracking when starting playback
            self.frame_times.clear()
            self.current_fps = 0.0
            self.last_frame_time = None
            self.show_frame()
    
    def show_frame(self) -> None:
        """Show current frame and schedule next."""
        if self.playing and self.cap and self.cap.isOpened():
            ret, self.frame = self.cap.read()
            if ret:
                self.current_frame += 1
                self.slider.setValue(self.current_frame)
                self.update_time_label()
                self.show_frame_on_label(self.frame)
                QTimer.singleShot(int(1000 / self.fps), self.show_frame)
            else:
                self.playing = False
    
    def _update_fps(self) -> None:
        """Calculate and update FPS based on frame timing."""
        current_time = time.time()
        
        if self.last_frame_time is not None:
            frame_delta = current_time - self.last_frame_time
            if frame_delta > 0:
                self.frame_times.append(frame_delta)
                
                # Calculate average FPS from frame deltas
                if len(self.frame_times) > 0:
                    avg_delta = sum(self.frame_times) / len(self.frame_times)
                    self.current_fps = 1.0 / avg_delta if avg_delta > 0 else 0.0
                else:
                    self.current_fps = 0.0
                
                # Update FPS label
                self.fps_label.setText(f"FPS: {self.current_fps:.1f}")
                self.fps_label.show()
        
        self.last_frame_time = current_time
    
    def show_frame_on_label(self, frame: np.ndarray) -> None:
        """
        Display frame on label.
        
        Args:
            frame: Frame to display
        """
        if frame is None or frame.size == 0:
            return
        
        # Update FPS tracking
        self._update_fps()
        
        # Skip resize if frame is already correct size
        if frame.shape[1] == self.width and frame.shape[0] == self.height:
            resized_frame = frame
        else:
            frame_copy = frame.copy()
            resized_frame = cv2.resize(frame_copy, (self.width, self.height))
        
        cv2_image = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
        
        bytes_per_line = cv2_image.strides[0]
        q_image = QImage(
            cv2_image.data.tobytes(),
            cv2_image.shape[1],
            cv2_image.shape[0],
            bytes_per_line,
            QImage.Format_RGB888
        )
        
        self.current_pixmap = QPixmap.fromImage(q_image)
        self.image_label.setPixmap(self.current_pixmap)
    
    def pause_video(self) -> None:
        """Pause video playback."""
        if self.playing:
            self.playing = False
            if hasattr(self.parent, 'status_label'):
                self.parent.status_label.setText(f"Video {self.index + 1} Paused")
    
    def stop_video(self) -> None:
        """Stop video playback."""
        if self.cap is not None:
            self.playing = False
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.current_frame = 0
            self.image_label.clear()
            self.slider.setValue(0)
            self.update_time_label()
            # Reset FPS tracking
            self.frame_times.clear()
            self.current_fps = 0.0
            self.last_frame_time = None
            self.fps_label.hide()
    
    def seek_video(self) -> None:
        """Seek to slider position."""
        if self.cap is not None:
            self.current_frame = self.slider.value()
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
            self.update_time_label()
            if not self.playing:
                self.show_frame()
    
    def update_time_label(self) -> None:
        """Update time label."""
        current_time = self.convert_frame_to_time(self.current_frame, self.fps)
        total_time = self.convert_frame_to_time(self.total_frames, self.fps)
        self.time_label.setText(f"{current_time} / {total_time}")
    
    @staticmethod
    def convert_frame_to_time(frame: int, fps: float) -> str:
        """
        Convert frame number to time string.
        
        Args:
            frame: Frame number
            fps: Frames per second
            
        Returns:
            Time string in mm:ss.sss format
        """
        total_seconds = frame / fps
        minutes = int(total_seconds // 60)
        seconds = int(total_seconds % 60)
        milliseconds = int((total_seconds % 1) * 1000)
        return f"{minutes:02}:{seconds:02}.{milliseconds:03}"
    
    def seek_to_timestamp(self, timestamp: Optional[str] = None) -> None:
        """
        Seek to timestamp.
        
        Args:
            timestamp: Timestamp string (mm:ss.sss) or None to use input field
        """
        if timestamp is None:
            timestamp = self.seek_input.text()
        
        try:
            minutes, rest = timestamp.split(":")
            seconds, milliseconds = rest.split(".")
            minutes = int(minutes)
            seconds = int(seconds)
            milliseconds = int(milliseconds)
            
            total_time_in_seconds = minutes * 60 + seconds + milliseconds / 1000.0
            frame_number = int(total_time_in_seconds * self.fps)
            
            self.slider.setValue(frame_number)
            self.current_frame = frame_number
            if self.cap:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
            self.update_time_label()
            if not self.playing:
                self.show_frame()
        except (ValueError, AttributeError) as e:
            logger.warning(f"Invalid timestamp format: {timestamp}. Use mm:ss.sss")


class SourceVideoPanel(VideoPanel):
    """Source video panel with ROI selection."""
    
    def __init__(self, parent, index: int, width: int = 500, height: int = 300):
        """
        Initialize source video panel.
        
        Args:
            parent: Parent widget
            index: Panel index
            width: Panel width
            height: Panel height
        """
        super().__init__(parent, index, width, height)
        self.image_label.setFixedSize(self.width, self.height)
        
        # Add crop rectangle
        self.crop_rectangle = CropRectangle(
            self.image_label,
            initial_width=width,
            initial_height=height
        )
        self.crop_rectangle.setFixedSize(self.width, self.height)
        self.crop_rectangle.move(0, 0)
        self.crop_rectangle.center_crop_rectangle()
        
        # Open button
        self.open_button = QPushButton("Open Video")
        self.controls_layout.addWidget(self.open_button)
        self.open_button.clicked.connect(self.open_video)
    
    def open_video(self) -> None:
        """Open video file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Video",
            "",
            "Video Files (*.mp4 *.avi *.mkv)"
        )
        
        if file_path:
            try:
                validate_video_path(file_path)
                self.cap = cv2.VideoCapture(file_path)
                
                if not self.cap.isOpened():
                    logger.error(f"Failed to open video: {file_path}")
                    if hasattr(self.parent, 'status_label'):
                        self.parent.status_label.setText(f"Failed to open: {file_path}")
                    return
                
                self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.fps = self.cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
                self.playing = False
                self.current_frame = 0
                self.slider.setMaximum(self.total_frames)
                self.update_time_label()
                self.show_preview()
                
                if hasattr(self.parent, 'status_label'):
                    self.parent.status_label.setText(f"Loaded: {file_path}")
                logger.info(f"Video loaded: {file_path}")
            
            except Exception as e:
                logger.error(f"Error opening video: {e}", exc_info=True)
                if hasattr(self.parent, 'status_label'):
                    self.parent.status_label.setText(f"Error: {str(e)}")


class ResultVideoPanel(VideoPanel):
    """Result video panel for displaying processed output."""
    
    def __init__(self, parent, width: int, height: int):
        """
        Initialize result video panel.
        
        Args:
            parent: Parent widget
            width: Panel width
            height: Panel height
        """
        super().__init__(parent, 3, width, height)
        self.is_streaming = False
        self.image_label.setFixedSize(self.width, self.height)
    
    def pre_stream(self, total_frames: int, fps: Optional[float] = None) -> None:
        """
        Prepare for streaming.
        
        Args:
            total_frames: Total number of frames
            fps: FPS to use (None = use DEFAULT_FPS)
        """
        if not self.is_streaming:
            self.total_frames = total_frames
            self.fps = fps if fps is not None else DEFAULT_FPS
            self.current_frame = 0
            self.slider.setMaximum(self.total_frames)
            self.update_time_label()
            if hasattr(self.parent, 'status_label'):
                self.parent.status_label.setText("Streaming...")
            self.is_streaming = True
            # Reset FPS tracking for streaming
            self.frame_times.clear()
            self.current_fps = 0.0
            self.last_frame_time = None
    
    def stream_frame(self, frame: np.ndarray) -> None:
        """
        Stream a processed frame.
        
        Args:
            frame: Frame to display
        """
        if self.is_streaming:
            # Frame should already be correct size from processing
            # Resize will be handled in show_frame_on_label if needed
            
            self.current_frame += 1
            
            # Batch widget updates: update slider and time label every 5 frames
            if self.current_frame % 5 == 0 or self.current_frame == 1:
                self.slider.setValue(self.current_frame)
                self.update_time_label()
            
            # Always update image display (visual feedback is most important)
            self.show_frame_on_label(frame)

