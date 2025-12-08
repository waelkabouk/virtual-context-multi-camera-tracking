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
from .workers.detector_loader import DetectorLoaderWorker
from .workers.result_loader import ResultLoaderWorker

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
        
        # YOLO detector (loaded asynchronously)
        self.detector: Optional[ObjectDetector] = None
        self.detector_loader: Optional[DetectorLoaderWorker] = None
        self.result_loader: Optional[ResultLoaderWorker] = None
        
        # Store processing caps for cleanup on cancel
        self.processing_caps: List[cv2.VideoCapture] = []
        
        self._setup_ui()
        # Load detector asynchronously after UI setup
        self._load_detector_async()
        logger.info("Application initialized")
    
    def _load_detector_async(self) -> None:
        """Load YOLO detector asynchronously."""
        self.status_label.setText("Status: Loading detector...")
        self.detector_loader = DetectorLoaderWorker(
            model_path=self.config.model_path,
            conf_threshold=self.config.model_conf_threshold,
            iou_threshold=self.config.model_iou_threshold,
            tracker_config_path=self.config.model_tracker_config,
            classes=self.config.model_classes
        )
        self.detector_loader.detector_loaded.connect(self._on_detector_loaded)
        self.detector_loader.error.connect(self._on_detector_error)
        self.detector_loader.start()
    
    def _on_detector_loaded(self, detector: ObjectDetector) -> None:
        """Handle detector loaded signal."""
        self.detector = detector
        self.status_label.setText("Status: Ready")
        logger.info("YOLO detector loaded successfully")
    
    def _on_detector_error(self, error_msg: str) -> None:
        """Handle detector loading error."""
        self.detector = None
        self.status_label.setText(f"Status: {error_msg}")
        logger.error(f"Detector loading failed: {error_msg}")
    
    def _disable_controls(self) -> None:
        """Disable all controls during processing."""
        # Change process button to cancel button
        self.process_button.setText("Cancel Processing")
        self.process_button.setEnabled(True)
        # Disconnect process_videos and connect cancel handler
        self.process_button.clicked.disconnect()
        self.process_button.clicked.connect(self._cancel_processing)
        
        self.default_parameters_button.setEnabled(False)
        self.normalize_checkbox.setEnabled(False)
        self.stack_checkbox.setEnabled(False)
        self.yolo_checkbox.setEnabled(False)
        # Disable video panel controls
        for panel in self.panels:
            panel.play_button.setEnabled(False)
            panel.pause_button.setEnabled(False)
            panel.stop_button.setEnabled(False)
            panel.open_button.setEnabled(False)
            panel.slider.setEnabled(False)
            panel.seek_button.setEnabled(False)
            panel.seek_input.setEnabled(False)
        # Disable result panel controls if it exists
        if self.result_panel is not None:
            self.result_panel.play_button.setEnabled(False)
            self.result_panel.pause_button.setEnabled(False)
            self.result_panel.stop_button.setEnabled(False)
            self.result_panel.slider.setEnabled(False)
            self.result_panel.seek_button.setEnabled(False)
            self.result_panel.seek_input.setEnabled(False)
    
    def _enable_controls(self) -> None:
        """Re-enable all controls after processing."""
        # Restore process button
        self.process_button.setText("Process Videos")
        self.process_button.setEnabled(True)
        # Disconnect cancel handler and reconnect process_videos
        self.process_button.clicked.disconnect()
        self.process_button.clicked.connect(self.process_videos)
        
        self.default_parameters_button.setEnabled(True)
        self.normalize_checkbox.setEnabled(True)
        self.stack_checkbox.setEnabled(True)
        self.yolo_checkbox.setEnabled(True)
        # Re-enable video panel controls
        for panel in self.panels:
            panel.play_button.setEnabled(True)
            panel.pause_button.setEnabled(True)
            panel.stop_button.setEnabled(True)
            panel.open_button.setEnabled(True)
            panel.slider.setEnabled(True)
            panel.seek_button.setEnabled(True)
            panel.seek_input.setEnabled(True)
        # Re-enable result panel controls if it exists
        if self.result_panel is not None:
            self.result_panel.play_button.setEnabled(True)
            self.result_panel.pause_button.setEnabled(True)
            self.result_panel.stop_button.setEnabled(True)
            self.result_panel.slider.setEnabled(True)
            self.result_panel.seek_button.setEnabled(True)
            self.result_panel.seek_input.setEnabled(True)
    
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
            
            # Check if all videos are loaded and get file paths
            video_paths = []
            for panel in self.panels:
                if panel.video_path and panel.cap is not None and panel.cap.isOpened():
                    video_paths.append(panel.video_path)
                else:
                    self.status_label.setText(
                        f"Please load all {self.config.ui_num_cameras} videos before processing."
                    )
                    return
            
            if len(video_paths) < self.config.ui_num_cameras:
                self.status_label.setText(
                    f"Please load all {self.config.ui_num_cameras} videos before processing."
                )
                return
            
            # Create separate VideoCapture instances for processing (thread safety)
            # This ensures processing and playback don't share VideoCapture objects
            caps = []
            for video_path in video_paths:
                processing_cap = cv2.VideoCapture(video_path)
                if not processing_cap.isOpened():
                    # Release already created caps
                    for cap in caps:
                        cap.release()
                    self.status_label.setText(f"Failed to open video for processing: {video_path}")
                    return
                caps.append(processing_cap)
            
            # Store caps for cleanup on cancel
            self.processing_caps = caps
            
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
            
            # Check if YOLO is requested but detector not loaded
            if self.yolo_checkbox.isChecked() and self.detector is None:
                self.status_label.setText("Status: Detector is still loading. Please wait...")
                QMessageBox.warning(
                    self,
                    "Detector Not Ready",
                    "YOLO detector is still loading. Please wait for it to finish before processing with YOLO enabled."
                )
                return
            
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
            self._disable_controls()
            
            # Start processing
            self.worker.start()
            logger.info("Video processing started")
        
        except Exception as e:
            error_msg = f"Processing error: {str(e)}"
            logger.error(error_msg, exc_info=True)
            self.status_label.setText(error_msg)
            # Cleanup and re-enable controls on error
            self._cleanup_processing_caps()
            self._enable_controls()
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
        # Wait for processing worker to finish before cleanup
        if self.worker and self.worker.isRunning():
            self.worker.wait(5000)  # Wait up to 5 seconds
        
        self._cleanup_processing_caps()
        self._enable_controls()
        self.status_label.setText("Status: Loading result video...")
        
        # Clean up worker reference
        self.worker = None
        
        # Load result video asynchronously - store as instance variable to prevent garbage collection
        self.result_loader = ResultLoaderWorker(output_path, self.detected_fps or 30)
        self.result_loader.result_loaded.connect(self._on_result_loaded)
        self.result_loader.error.connect(self._on_result_error)
        self.result_loader.start()
    
    def _on_result_loaded(self, cap, total_frames: int, fps: float) -> None:
        """Handle result video loaded signal."""
        try:
            self.result_panel.cap = cap
            self.result_panel.total_frames = total_frames
            self.result_panel.fps = fps
            self.result_panel.slider.setMaximum(total_frames)
            self.result_panel.show_preview()
            self.result_panel.is_streaming = False
            
            self.status_label.setText(
                f"Processing completed. {total_frames} frames processed."
            )
            logger.info(f"Result video loaded successfully")
        except Exception as e:
            error_msg = f"Error setting up result: {str(e)}"
            logger.error(error_msg, exc_info=True)
            self.status_label.setText(error_msg)
            QMessageBox.critical(self, "Error", error_msg)
        finally:
            # Wait for result_loader thread to finish and clean up
            if self.result_loader and self.result_loader.isRunning():
                self.result_loader.wait(2000)  # Wait up to 2 seconds
            self.result_loader = None
    
    def _on_result_error(self, error_msg: str) -> None:
        """Handle result loading error."""
        logger.error(f"Result loading error: {error_msg}")
        self.status_label.setText(f"Error: {error_msg}")
        QMessageBox.critical(self, "Error", error_msg)
        # Wait for result_loader thread to finish and clean up
        if self.result_loader and self.result_loader.isRunning():
            self.result_loader.wait(2000)  # Wait up to 2 seconds
        self.result_loader = None
    
    def _cancel_processing(self) -> None:
        """Cancel ongoing processing."""
        if self.worker and self.worker.isRunning():
            logger.info("Cancelling processing...")
            self.status_label.setText("Status: Cancelling processing...")
            self.worker.cancel()
            # Wait a bit for worker to stop
            self.worker.wait(2000)
            # Cleanup will happen in _on_processing_finished or _on_processing_error
            self._cleanup_processing_caps()
            self._enable_controls()
            self.status_label.setText("Status: Processing cancelled")
            logger.info("Processing cancelled by user")
    
    def _cleanup_processing_caps(self) -> None:
        """Clean up processing VideoCapture objects."""
        for cap in self.processing_caps:
            if cap is not None and cap.isOpened():
                cap.release()
        self.processing_caps = []
        
        # Also cleanup worker caps if they exist
        if self.worker and hasattr(self.worker, 'caps'):
            for cap in self.worker.caps:
                if cap is not None and cap.isOpened():
                    cap.release()
    
    def _on_processing_error(self, error_msg: str) -> None:
        """Handle processing error."""
        # Wait for processing worker to finish before cleanup
        if self.worker and self.worker.isRunning():
            self.worker.wait(5000)  # Wait up to 5 seconds
        
        self._cleanup_processing_caps()
        self._enable_controls()
        self.status_label.setText(f"Error: {error_msg}")
        logger.error(f"Processing error: {error_msg}")
        
        # Clean up worker reference
        self.worker = None
        
        QMessageBox.critical(self, "Processing Error", error_msg)
    
    def closeEvent(self, event) -> None:
        """Handle window close event with proper cleanup."""
        self.is_running = False
        
        # Cancel detector loader if running
        if self.detector_loader and self.detector_loader.isRunning():
            self.detector_loader.terminate()
            self.detector_loader.wait(2000)
        
        # Cancel processing worker if running
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(5000)  # Wait up to 5 seconds
        
        # Cancel result loader if running
        if self.result_loader and self.result_loader.isRunning():
            self.result_loader.terminate()
            self.result_loader.wait(2000)
        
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

