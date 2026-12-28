"""Vehicle re-identification features."""

from typing import List
import cv2
import numpy as np
from ..utils.exceptions import ModelLoadError

INPUT_SIZE = (208, 208)
CPU_THREADS = 3


class VehicleEmbedder:
    """Runs the Open Model Zoo `vehicle-reid-0001` network (OSNet, VeRi-776) on the CPU."""

    def __init__(self, model_path: str):
        """
        Load the network.

        Args:
            model_path: Path to osnet_ain_x1_0_vehicle_reid.onnx

        Raises:
            ModelLoadError: If the model cannot be loaded
        """
        try:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = CPU_THREADS
            options.log_severity_level = 3
            # Waiting threads would otherwise keep their cores busy and slow down the detector
            options.add_session_config_entry('session.intra_op.allow_spinning', '0')
            self._session = ort.InferenceSession(
                str(model_path), options, providers=['CPUExecutionProvider']
            )
        except Exception as e:
            raise ModelLoadError(f"Failed to load vehicle re-ID model: {e}") from e
        self._input = self._session.get_inputs()[0].name

    def __call__(self, crops: List[np.ndarray]) -> np.ndarray:
        """
        Compute one unit feature vector per vehicle crop.

        Args:
            crops: BGR vehicle images

        Returns:
            Array (N, 512)
        """
        vectors = []
        for crop in crops:
            image = cv2.cvtColor(cv2.resize(crop, INPUT_SIZE), cv2.COLOR_BGR2RGB)
            blob = image.transpose(2, 0, 1)[None].astype(np.float32)
            vector = self._session.run(None, {self._input: blob})[0].ravel()
            vectors.append(vector / (np.linalg.norm(vector) + 1e-6))
        return np.array(vectors)
