"""Multi-camera tracking application source package."""

# PyQt5 brings an old copy of the Microsoft C++ runtime. If Qt is loaded first,
# ONNX Runtime gets that copy and crashes the process, so it has to be loaded here.
try:
    import onnxruntime  # noqa: F401
except ImportError:
    pass  # reported when the re-ID model is loaded
