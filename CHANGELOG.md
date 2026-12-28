# Changelog

## 2.0 (2026-12-28)

Compared with the code before this version. The thesis code is tagged `v1.0-thesis`.

### Added

- Optional cross-camera hand-off: gives a vehicle its ID back in the next view, based on travel time and appearance. It is
  **not part of the thesis method** and is off by default (`handoff.enabled`).
- `false_objects` in the presets, for things that the network mistakes for vehicles.
- Presets for the daytime and dusk recordings, and saving of own presets.
- Synchronized playback of all cameras, drag and drop, keyboard control, and display of speed and remaining time.
- A colour for each vehicle ID.

### Changed

- Every frame is detected and tracked, instead of every second one.
- Default model `yolo11s` with input size 1216, instead of `yolo11x` with 640.
- ByteTrack settings: weak boxes from a confidence of 0.1 reach its second association stage, and `fuse_score` is off.
- Reading, detection, identification and writing run in parallel.
- The start point of a camera is stored separately from the playback position.
- Every run writes a new output file.

### Fixed

- IDs and tracks were carried over from one run to the next.
- One vehicle could get two boxes of different classes.
- Cancelling could release videos that were still being read.
- Some processing errors were reported as a finished run.
- The output could be stretched, because its width ignored the normalization.
- 29.97 FPS was written as 29 FPS instead of 30.
- Seeking in a paused video did not update the picture.
- Times such as `00:02.5` were read as 2.005 s.
- `python src/main.py` did not start.
- ONNX Runtime could crash when Qt was loaded first.
- `requirements.txt` installed PyTorch without GPU support on Windows.

## 1.0 (thesis)

Original implementation of the MSc thesis: normalized and stacked camera views, one YOLOv11 and ByteTrack pass, no
re-identification. Tag `v1.0-thesis`.
