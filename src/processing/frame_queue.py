"""Frame queue for synchronized multi-camera reading."""

from typing import List, Optional, Tuple
import cv2
import numpy as np
from collections import deque


class FrameQueue:
    """Queue for synchronized multi-camera frame reading."""
    
    def __init__(self, buffer_size: int = 10):
        """
        Initialize frame queue.
        
        Args:
            buffer_size: Maximum buffer size per camera
        """
        self.buffer_size = buffer_size
        self.queues: List[deque] = []
        self.caps: List[cv2.VideoCapture] = []
    
    def add_camera(self, cap: cv2.VideoCapture) -> int:
        """
        Add a camera to the queue.
        
        Args:
            cap: VideoCapture object
            
        Returns:
            Camera index
        """
        self.caps.append(cap)
        self.queues.append(deque(maxlen=self.buffer_size))
        return len(self.caps) - 1
    
    def read_frames(self) -> Optional[List[np.ndarray]]:
        """
        Read synchronized frames from all cameras.
        
        Returns:
            List of frames or None if any camera fails
        """
        frames = []
        
        for i, cap in enumerate(self.caps):
            if not cap.isOpened():
                return None
            
            ret, frame = cap.read()
            if not ret or frame is None:
                return None
            
            frames.append(frame)
            self.queues[i].append(frame)
        
        return frames
    
    def get_buffered_frames(self) -> Optional[List[np.ndarray]]:
        """
        Get most recent frames from buffers.
        
        Returns:
            List of frames or None if buffers are empty
        """
        if not all(queue for queue in self.queues):
            return None
        
        return [queue[-1] for queue in self.queues]
    
    def clear(self) -> None:
        """Clear all queues."""
        for queue in self.queues:
            queue.clear()
    
    def __len__(self) -> int:
        """Get number of cameras."""
        return len(self.caps)

