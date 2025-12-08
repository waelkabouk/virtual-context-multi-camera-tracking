"""Main application window."""

from typing import List, Optional, Tuple
import os
import yaml
from pathlib import Path
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
    QGridLayout, QCheckBox, QPushButton, QMessageBox
)
from PyQt5.QtCore import Qt
import cv2
from ..utils.config import Config
from ..utils.exceptions import ConfigError, ProcessingError
from ..utils.logger import setup_logger
from ..vision.detector import ObjectDetector
from ..processing.worker_thread import ProcessingWorker
from .video_panel import SourceVideoPanel, ResultVideoPanel

logger = setup_logger()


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
        self.is_running = True
        self.worker: Optional[ProcessingWorker] = None
        self.detected_fps: Optional[int] = None  # Store detected FPS for later use
        
        # Load YOLO detector
        self.detector: Optional[ObjectDetector] = None
        self._load_detector()
        
        self._setup_ui()
        logger.info("Application initialized")
    
    def _load_detector(self) -> None:
        """Load YOLO detector."""
        try:
            self.detector = ObjectDetector(
                model_path=self.config.model_path,
                conf_threshold=self.config.model_conf_threshold,
                iou_threshold=self.config.model_iou_threshold,
                tracker_config_path=self.config.model_tracker_config,
                classes=self.config.model_classes
            )
            logger.info("YOLO detector loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load detector: {e}", exc_info=True)
            self.detector = None
    
    def _setup_ui(self) -> None:
        """Set up UI components."""
        self.setWindowTitle("Virtual Context of Multi-Cameras")
        window_size = self.config.ui_window_size
        self.setGeometry(100, 100, window_size[0], window_size[1])
        
        # Central widget
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        
        # Grid layout for video panels
        self.grid_layout = QGridLayout()
        self.main_layout.addLayout(self.grid_layout)
        
        # Create source video panels
        num_cameras = self.config.ui_num_cameras
        source_width = self.config.ui_main_width // num_cameras
        source_height = self.config.ui_main_height
        
        self.panels: List[SourceVideoPanel] = [
            SourceVideoPanel(self, i, source_width, source_height)
            for i in range(num_cameras)
        ]
        
        for i, panel in enumerate(self.panels):
            self.grid_layout.addWidget(panel, 0, i)
        
        # Default parameters button
        self.default_parameters_button = QPushButton("Use Default Parameters")
        self.default_parameters_button.clicked.connect(self.set_default_parameters)
        self.main_layout.addWidget(self.default_parameters_button)
        
        # Checkboxes
        self.checkbox_layout = QHBoxLayout()
        self.normalize_checkbox = QCheckBox("Normalize Videos")
        self.stack_checkbox = QCheckBox("Stack Horizontally")
        self.yolo_checkbox = QCheckBox("Apply YOLO")
        
        self.checkbox_layout.addWidget(self.normalize_checkbox)
        self.checkbox_layout.addWidget(self.stack_checkbox)
        self.checkbox_layout.addWidget(self.yolo_checkbox)
        self.main_layout.addLayout(self.checkbox_layout)
        
        # Process button
        self.process_button = QPushButton("Process Videos")
        self.process_button.clicked.connect(self.process_videos)
        self.main_layout.addWidget(self.process_button)
        
        # Result panel (created on demand)
        self.result_panel: Optional[ResultVideoPanel] = None
        
        # Status label
        self.status_label = QLabel("Status: Ready")
        self.status_label.setStyleSheet("background-color: #2c3e50; color: white; font: 12pt;")
        self.main_layout.addWidget(self.status_label)
    
    def set_default_parameters(self) -> None:
        """Load default ROI parameters and timestamps from config."""
        try:
            presets_path = Path("config/roi_presets.yaml")
            if not presets_path.exists():
                # Fallback to old format
                self._load_old_parameters()
                return
            
            with open(presets_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            
            preset = data.get('presets', {}).get('default', [])
            
            if len(preset) < len(self.panels):
                raise ConfigError(f"Not enough presets: {len(preset)} < {len(self.panels)}")
            
            for i, panel in enumerate(self.panels):
                if i < len(preset):
                    roi_data = preset[i]
                    roi = roi_data.get('roi', [0, 0, 500, 300])
                    start_time = roi_data.get('start_time', '00:00.000')
                    
                    panel.crop_rectangle.set_rectangle_dimensions(*roi)
                    panel.seek_to_timestamp(start_time)
            
            self.status_label.setText("Default parameters applied")
            logger.info("Default parameters loaded")
        
        except Exception as e:
            error_msg = f"Error loading parameters: {str(e)}"
            logger.error(error_msg, exc_info=True)
            self.status_label.setText(error_msg)
    
    def _load_old_parameters(self) -> None:
        """Load parameters from old default_parameters.txt format."""
        try:
            old_path = Path("default_parameters.txt")
            if not old_path.exists():
                raise ConfigError("No parameter file found")
            
            with open(old_path, 'r', encoding='utf-8') as f:
                data = []
                for line in f:
                    values = line.strip().split(',')
                    if len(values) >= 5:
                        x1 = int(values[0])
                        y1 = int(values[1])
                        width = int(values[2])
                        height = int(values[3])
                        start_time = values[4]
                        data.append((x1, y1, width, height, start_time))
            
            for i, panel in enumerate(self.panels):
                if i < len(data):
                    panel.crop_rectangle.set_rectangle_dimensions(*data[i][:4])
                    panel.seek_to_timestamp(data[i][4])
            
            self.status_label.setText("Default parameters applied (legacy format)")
            logger.info("Loaded parameters from legacy format")
        
        except Exception as e:
            error_msg = f"Error loading legacy parameters: {str(e)}"
            logger.error(error_msg, exc_info=True)
            self.status_label.setText(error_msg)
    
    def process_videos(self) -> None:
        """Process videos with selected options."""
        if self.worker and self.worker.isRunning():
            QMessageBox.warning(self, "Processing", "Processing is already in progress.")
            return
        
        try:
            # Collect starting frames and update dimensions
            start_frames = [panel.slider.value() for panel in self.panels]
            result_video_height = self.config.ui_main_height
            result_video_width = 0
            
            rois: List[Tuple[int, int, int, int]] = []
            
            for i, panel in enumerate(self.panels):
                panel.update_dimensions()
                rois.append((panel.x, panel.y, panel.width, panel.height))
                result_video_width += panel.width
                if panel.height > 0:
                    result_video_height = min(result_video_height, panel.height)
            
            # Set minimum dimensions
            result_video_height = max(result_video_height, 100)
            result_video_width = max(result_video_width, 100)
            
            # Create or update result panel
            if self.result_panel is None:
                self.result_panel = ResultVideoPanel(
                    self,
                    width=result_video_width,
                    height=result_video_height
                )
                self.main_layout.addWidget(self.result_panel)
            else:
                self.result_panel.width = result_video_width
                self.result_panel.height = result_video_height
                self.result_panel.image_label.setFixedSize(result_video_width, result_video_height)
            
            # Check if all videos are loaded
            caps = []
            for panel in self.panels:
                if panel.cap is not None and panel.cap.isOpened():
                    caps.append(panel.cap)
            
            if len(caps) < self.config.ui_num_cameras:
                self.status_label.setText(
                    f"Please load all {self.config.ui_num_cameras} videos before processing."
                )
                return
            
            # Auto-detect input FPS from first video
            input_fps = caps[0].get(cv2.CAP_PROP_FPS)
            if input_fps and input_fps > 0:
                self.detected_fps = int(input_fps)
                logger.info(f"Detected input FPS: {self.detected_fps}")
            else:
                # Fallback to config default if FPS detection fails
                self.detected_fps = self.config.processing_output_fps
                logger.warning(f"Failed to detect FPS, using default: {self.detected_fps}")
            
            # Calculate total frames
            min_frame_count = float('inf')
            for cap, start_frame in zip(caps, start_frames):
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                available = total - start_frame
                if available > 0:
                    min_frame_count = min(min_frame_count, available)
            
            if min_frame_count == float('inf') or min_frame_count <= 0:
                self.status_label.setText("Invalid frame count detected")
                return
            
            # Setup result panel
            if hasattr(self.result_panel, 'cap') and self.result_panel.cap:
                self.result_panel.cap.release()
            self.result_panel.is_streaming = False
            self.result_panel.pre_stream(
                min(min_frame_count, self.config.processing_max_frames),
                fps=self.detected_fps
            )
            
            output_size = (result_video_width, result_video_height)
            self.result_panel.width = output_size[0]
            self.result_panel.height = output_size[1]
            self.result_panel.image_label.setFixedSize(output_size[0], output_size[1])
            
            # Prepare output path
            output_dir = Path(self.config.processing_output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = str(output_dir / self.config.processing_output_filename)
            
            # Create worker thread
            detector = self.detector if self.yolo_checkbox.isChecked() else None
            source_width = self.config.ui_main_width // self.config.ui_num_cameras
            
            self.worker = ProcessingWorker(
                caps=caps,
                start_frames=start_frames,
                rois=rois,
                output_path=output_path,
                output_size=output_size,
                normalize=self.normalize_checkbox.isChecked(),
                stack=self.stack_checkbox.isChecked(),
                detector=detector,
                max_frames=self.config.processing_max_frames,
                source_width=source_width,
                source_height=self.config.ui_main_height,
                output_fps=self.detected_fps,
                output_codec=self.config.processing_output_codec
            )
            
            # Connect signals
            self.worker.progress_updated.connect(self._on_progress_updated)
            self.worker.frame_processed.connect(self._on_frame_processed)
            self.worker.finished.connect(self._on_processing_finished)
            self.worker.error.connect(self._on_processing_error)
            
            # Disable controls
            self.process_button.setEnabled(False)
            self.process_button.setText("Processing...")
            
            # Start processing
            self.worker.start()
            logger.info("Video processing started")
        
        except Exception as e:
            error_msg = f"Processing error: {str(e)}"
            logger.error(error_msg, exc_info=True)
            self.status_label.setText(error_msg)
            QMessageBox.critical(self, "Error", error_msg)
    
    def _on_progress_updated(self, current: int, total: int) -> None:
        """Handle progress update."""
        percentage = int((current / total) * 100) if total > 0 else 0
        self.status_label.setText(f"Processing: {current}/{total} frames ({percentage}%)")
    
    def _on_frame_processed(self, frame) -> None:
        """Handle processed frame."""
        if self.result_panel:
            self.result_panel.stream_frame(frame)
    
    def _on_processing_finished(self, output_path: str) -> None:
        """Handle processing completion."""
        self.process_button.setEnabled(True)
        self.process_button.setText("Process Videos")
        
        try:
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                self.result_panel.cap = cv2.VideoCapture(output_path)
                self.result_panel.total_frames = int(
                    self.result_panel.cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )
                # Use detected FPS instead of reading from output video
                self.result_panel.fps = self.detected_fps if self.detected_fps else 30
                self.result_panel.slider.setMaximum(self.result_panel.total_frames)
                self.result_panel.show_preview()
                self.result_panel.is_streaming = False
                
                frame_count = self.result_panel.total_frames
                self.status_label.setText(
                    f"Processing completed. {frame_count} frames processed."
                )
                logger.info(f"Processing completed: {output_path}")
            else:
                raise ProcessingError("Result video file is empty or missing")
        
        except Exception as e:
            error_msg = f"Error loading result: {str(e)}"
            logger.error(error_msg, exc_info=True)
            self.status_label.setText(error_msg)
            QMessageBox.critical(self, "Error", error_msg)
    
    def _on_processing_error(self, error_msg: str) -> None:
        """Handle processing error."""
        self.process_button.setEnabled(True)
        self.process_button.setText("Process Videos")
        self.status_label.setText(f"Error: {error_msg}")
        logger.error(f"Processing error: {error_msg}")
        QMessageBox.critical(self, "Processing Error", error_msg)
    
    def closeEvent(self, event) -> None:
        """Handle window close event with proper cleanup."""
        self.is_running = False
        
        # Cancel worker if running
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(5000)  # Wait up to 5 seconds
        
        # Release all video resources
        for panel in self.panels:
            if panel.cap:
                panel.cap.release()
        
        if self.result_panel and hasattr(self.result_panel, 'cap') and self.result_panel.cap:
            self.result_panel.cap.release()
        
        # Clean up references
        for panel in self.panels:
            panel.frame = None
            panel.current_pixmap = None
        
        cv2.destroyAllWindows()
        logger.info("Application closed")
        event.accept()

