"""Background video processing worker thread."""

from typing import Any, List, Optional, Sequence, Tuple
import queue
import sys
import threading
import time
import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from ..utils.exceptions import ProcessingError
from ..utils.logger import setup_logger
from .frame_processor import FrameProcessor
from .video_processor import VideoProcessor

logger = setup_logger()

# Cap at 60 FPS to prevent UI overload
MAX_UI_FPS_CAP = 60

# Frames buffered between two pipeline stages
QUEUE_SIZE = 15

# OpenCV would use every core for small resizes and starve the inference thread
OPENCV_THREADS = 2

# With Python's default of 5 ms the detection thread waits too long for its turn
THREAD_SWITCH_SECONDS = 0.0005


class ProcessingWorker(QThread):
    """
    Background worker for video processing.

    The stages run in parallel, so the slowest one sets the frame rate:
    read + crop + stack -> detect (GPU) -> identify + annotate -> write
    """

    # Signals
    progress_updated = pyqtSignal(int, int)  # current_frame, total_frames
    frame_processed = pyqtSignal(np.ndarray)  # processed frame
    handoffs_found = pyqtSignal(list)  # [(route name, ID, frame, tracker ID in the view left), ...]
    finished = pyqtSignal(str)  # output path
    cancelled = pyqtSignal()
    error = pyqtSignal(str)  # error message

    def __init__(
        self,
        caps: List[cv2.VideoCapture],
        start_frames: List[int],
        rois: List[Tuple[int, int, int, int]],
        output_path: str,
        output_size: Tuple[int, int],
        normalize: bool = False,
        stack: bool = False,
        detector=None,
        max_frames: int = 3000,
        source_width: int = 500,
        source_height: int = 300,
        output_fps: Optional[int] = None,
        output_codec: str = 'mp4v',
        routes: Sequence = (),
        false_objects: Sequence[Tuple[int, Tuple[float, float, float, float]]] = ()
    ):
        """
        Initialize processing worker.

        Args:
            caps: List of VideoCapture objects
            start_frames: List of starting frame numbers
            rois: List of ROI tuples (x, y, width, height)
            output_path: Output video path
            output_size: Output video size (width, height)
            normalize: Whether to normalize frames
            stack: Whether to stack frames horizontally
            detector: ObjectDetector instance (optional)
            max_frames: Maximum frames to process
            source_width: Source video width
            source_height: Source video height
            output_fps: Output video FPS (None = use default from config)
            output_codec: Output video codec
            routes: Hand-off routes between the views (used when the views are
                normalized and stacked)
            false_objects: Things that are mistaken for vehicles, as (view, box)
                with the box x1, y1, x2, y2 in panel coordinates, like the ROIs
        """
        super().__init__()
        self.caps = caps
        self.start_frames = start_frames
        self.rois = rois
        self.output_path = output_path
        self.output_size = output_size
        self.normalize = normalize
        self.stack = stack
        self.detector = detector
        self.max_frames = max_frames
        self.routes = routes if normalize and stack else ()
        self.false_objects = false_objects

        self.output_fps = output_fps if output_fps else 30
        self.frame_processor = FrameProcessor(output_fps=self.output_fps, output_codec=output_codec)
        self.video_processor = VideoProcessor(source_width, source_height)

        self.min_ui_update_interval = 1.0 / min(self.output_fps, MAX_UI_FPS_CAP)
        self._last_ui_update_time = 0.0

        self._stop = threading.Event()
        self._cancel_requested = False
        self._failure: Optional[Exception] = None

    def cancel(self) -> None:
        """Ask all stages to stop. The worker emits `cancelled` once it has."""
        self._cancel_requested = True
        self._stop.set()
        logger.info("Processing cancelled by user")

    def _put(self, target: queue.Queue, item: Any) -> bool:
        """Put an item, giving up when the pipeline is stopped."""
        while not self._stop.is_set():
            try:
                target.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _get(self, source: queue.Queue) -> Any:
        """Get an item, or None when the pipeline is stopped or at its end."""
        while not self._stop.is_set():
            try:
                return source.get(timeout=0.2)
            except queue.Empty:
                continue
        return None

    def _stage(self, target, *args) -> threading.Thread:
        """Run a stage in a thread and stop the pipeline if it fails."""
        def guarded() -> None:
            try:
                target(*args)
            except Exception as e:
                logger.error(f"{target.__name__} failed: {e}", exc_info=True)
                self._failure = self._failure or e
                self._stop.set()

        thread = threading.Thread(target=guarded, name=target.__name__, daemon=True)
        thread.start()
        return thread

    def _read_stage(self, total_frames: int, output: queue.Queue) -> None:
        """Read, crop and stack the frames of all cameras."""
        for index in range(total_frames):
            if self._stop.is_set():
                return
            frames = self.frame_processor.read_frames_sync(self.caps)
            if not frames:
                logger.warning(f"Failed to read frames at index {index}")
                break
            sources = None
            if self.routes:
                sources = [self.video_processor.crop_source(f, roi) for f, roi in zip(frames, self.rois)]
            if not self._put(output, (self._compose(frames), sources)):
                return
        self._put(output, None)

    def _compose(self, frames: List[np.ndarray]) -> np.ndarray:
        """Build the frame that is shown, analysed and written."""
        if self.normalize:
            frames = self.video_processor.normalize_frames(frames, self.rois, self.output_size[1])
        if self.stack and len(frames) > 1:
            return self.video_processor.stack_frames_horizontally(frames)
        return frames[0]

    def _detect_stage(self, source: queue.Queue, output: queue.Queue) -> None:
        """Run the network on every frame."""
        while True:
            item = self._get(source)
            if item is None:
                break
            frame, sources = item
            detections = self.detector.detect(frame) if self.detector else None
            if not self._put(output, (frame, sources, detections)):
                return
        self._put(output, None)

    def _write_stage(self, writer: cv2.VideoWriter, source: queue.Queue) -> None:
        """Write the processed frames."""
        while True:
            frame = self._get(source)
            if frame is None:
                return
            self.frame_processor.write_frame(writer, frame, self.output_size)

    def _prepare_detector(self) -> None:
        """Start with fresh identities and the seams of this composite."""
        if not self.detector:
            return
        seams: List[int] = []
        frame_size = (0, 0)
        if self.routes:
            widths = self.video_processor.normalized_widths(self.rois, self.output_size[1])
            seams = np.cumsum(widths)[:-1].tolist()
            frame_size = (sum(widths), self.output_size[1])
        self.detector.start_run(
            self.output_fps, seams, frame_size, self.routes, self._locate_false_objects())

    def _locate_false_objects(self) -> List[Tuple[float, float, float, float]]:
        """Get the boxes of the known false objects in the composite."""
        if self.normalize:
            rois = self.rois
            sizes = [(width, self.output_size[1])
                     for width in self.video_processor.normalized_widths(rois, self.output_size[1])]
        else:
            # Whole camera images in their own size
            rois = [(0, 0, self.video_processor.source_width, self.video_processor.source_height)] * len(self.caps)
            sizes = [(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                     for cap in self.caps]
        shown = len(self.caps) if self.stack else 1
        boxes = [
            self.video_processor.locate_in_view(box, rois[view], sizes[view], sum(w for w, _ in sizes[:view]))
            for view, box in self.false_objects if view < shown
        ]
        return [box for box in boxes if box is not None]

    def _count_frames(self) -> int:
        """Number of frames available in every camera from its start frame."""
        available = [
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - start
            for cap, start in zip(self.caps, self.start_frames)
        ]
        if not available or min(available) <= 0:
            raise ProcessingError("A video has no frames left after its start time")
        return min(*available, self.max_frames)

    def run(self) -> None:
        """Execute video processing."""
        writer = None
        threads: List[threading.Thread] = []
        frame_count = 0
        switch_interval = sys.getswitchinterval()
        try:
            sys.setswitchinterval(THREAD_SWITCH_SECONDS)
            logger.info(f"Starting video processing: {self.output_path}")
            cv2.setNumThreads(OPENCV_THREADS)
            for cap, start_frame in zip(self.caps, self.start_frames):
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            total_frames = self._count_frames()
            self._prepare_detector()
            writer = self.frame_processor.create_video_writer(self.output_path, self.output_size)

            composed, detected, processed = (queue.Queue(maxsize=QUEUE_SIZE) for _ in range(3))
            threads = [
                self._stage(self._read_stage, total_frames, composed),
                self._stage(self._detect_stage, composed, detected),
                self._stage(self._write_stage, writer, processed)
            ]

            links_sent = 0
            while True:
                item = self._get(detected)
                if item is None:
                    break
                frame, sources, detections = item
                if detections is not None:
                    result = self.detector.identify(detections, sources)
                    links = self.detector.handoff.links if self.detector.handoff else []
                    if len(links) > links_sent:
                        # The frame of the decision, from which on the ID is visible
                        self.handoffs_found.emit([
                            (name, vehicle_id, frame_count, source_track)
                            for name, vehicle_id, _, _, source_track in links[links_sent:]
                        ])
                        links_sent = len(links)
                    frame = self.detector.annotate_frame(frame, result)
                if not self._put(processed, frame):
                    break
                frame_count += 1
                self._show(frame)
                self.progress_updated.emit(frame_count, total_frames)
            self._put(processed, None)
        except Exception as e:
            logger.error(f"Processing failed: {e}", exc_info=True)
            self._failure = self._failure or e
            self._stop.set()
        finally:
            # The captures and the writer may only be released once no stage uses them
            for thread in threads:
                thread.join()
            if writer is not None:
                writer.release()
            for cap in self.caps:
                cap.release()
            sys.setswitchinterval(switch_interval)

        if self._failure is not None:
            self.error.emit(f"Processing failed: {self._failure}")
        elif self._cancel_requested:
            self.cancelled.emit()
        elif frame_count == 0:
            self.error.emit("Processing failed: No frames processed")
        else:
            logger.info(f"Processing completed: {frame_count} frames")
            self.finished.emit(self.output_path)

    def _show(self, frame: np.ndarray) -> None:
        """Send a frame to the preview, at most at the video frame rate."""
        now = time.perf_counter()
        if now - self._last_ui_update_time < self.min_ui_update_interval:
            return
        # Advance by whole intervals: measuring from `now` would drop every
        # second frame when frames arrive slightly faster than the interval
        self._last_ui_update_time = max(
            self._last_ui_update_time + self.min_ui_update_interval,
            now - self.min_ui_update_interval
        )
        self.frame_processed.emit(frame)
