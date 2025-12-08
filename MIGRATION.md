# Migration Guide

This document describes the breaking changes and migration steps from the old codebase to the new refactored version.

## Breaking Changes

### 1. Project Structure

**Old Structure:**
```
project_root/
├── main.py
├── default_parameters.txt
└── ...
```

**New Structure:**
```
project_root/
├── src/
│   ├── main.py (new entry point)
│   ├── ui/
│   ├── processing/
│   ├── vision/
│   └── utils/
├── config/
│   ├── app_config.yaml
│   └── roi_presets.yaml
└── ...
```

### 2. Configuration System

**Old:** Hardcoded values and `default_parameters.txt`

**New:** YAML-based configuration system

- `config/app_config.yaml` - Main application configuration
- `config/roi_presets.yaml` - ROI presets (replaces `default_parameters.txt`)

### 3. Entry Point

**Old:** `python main.py`

**New:** `python -m src.main` or `python src/main.py`

### 4. Dependencies

**Changed:**
- `lap==0.4.0` → `lapx==0.9.2`
- All versions are now pinned

## Migration Steps

### Step 1: Update Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Migrate Configuration

1. **ROI Presets Migration:**

   Old `default_parameters.txt` format:
   ```
   0,0,500,300,00:00.500
   107,0,345,297,00:02.000
   111,0,389,291,00:03.300
   ```

   New `config/roi_presets.yaml` format:
   ```yaml
   presets:
     default:
       - roi: [0, 0, 500, 300]
         start_time: "00:00.500"
       - roi: [107, 0, 345, 297]
         start_time: "00:02.000"
       - roi: [111, 0, 389, 291]
         start_time: "00:03.300"
   ```

   The application will automatically try to load from the old format if the new format doesn't exist.

### Step 3: Update Model Path

If your model is not in `models/yolo11x.pt`, update `config/app_config.yaml`:

```yaml
model:
  path: "path/to/your/model.pt"
```

### Step 4: Run Application

```bash
python -m src.main
```

or

```bash
python src/main.py
```

## Configuration Reference

### app_config.yaml

```yaml
model:
  path: "models/yolo11x.pt"
  conf_threshold: 0.3
  iou_threshold: 0.5
  tracker_config: "config/bytetrack.yaml"
  classes: ["car", "truck", "bus", "motorbike"]

processing:
  max_frames: 3000
  output_fps: 30
  output_codec: "mp4v"
  output_dir: "data/output"
  output_filename: "result_video.mp4"

ui:
  main_width: 1500
  main_height: 300
  window_size: [1800, 800]
  num_cameras: 3

video:
  supported_formats: [".mp4", ".avi", ".mkv"]
```

## Troubleshooting

### Issue: ModuleNotFoundError

**Solution:** Ensure you're running from the project root directory.

### Issue: Configuration file not found

**Solution:** Copy `config/app_config.yaml` from the repository and adjust paths.

### Issue: Old parameters not loading

**Solution:** The application will try to load from `default_parameters.txt` if `config/roi_presets.yaml` doesn't exist. Ensure the old file is in the project root.

### Issue: Model not found

**Solution:** Update `config/app_config.yaml` with the correct model path, or place your model in `models/yolo11x.pt`.

## Backward Compatibility

The application maintains some backward compatibility:

- Old `default_parameters.txt` format is still supported (fallback)
- Old `main.py` is backed up as `main_old.py` for reference

However, the new structure is recommended for all new development.

