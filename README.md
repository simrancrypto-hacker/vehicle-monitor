# Vehicle Monitor — Custom 5-Class Traffic Detection

A computer vision pipeline built with **YOLOv8** and **Python** for multi-class traffic detection tailored to Indian road conditions, specifically adding support for `auto_rickshaw` alongside standard vehicle categories.

## Key Features
* **Custom 5-Class Detector:** Trained on `yolov8n.pt` to detect `car`, `motorcycle`, `auto_rickshaw`, `bus`, and `truck`.
* **Dataset Engineering:** Merged and normalized multiple raw datasets (`merge_datasets.py`) with class mapping and filtering to ensure clean label alignment (skipping non-target classes such as license-plate-only sets).
* **Strict Held-Out Evaluation:** Benchmarked against the baseline pretrained COCO YOLOv8 detector across ~20 frames using a strictly held-out test video (`city_traffic.mp4`).
* **Colab T4 Training Pipeline:** Configured for reproducible training at `imgsz=960`, `batch=16`, and `epochs=80`.

## Project Structure
```text
vehicle-monitor/
├── config.py                # Model paths and class name mappings (VEHICLE_MODEL_PATH, VEHICLE_CLASS_NAMES)
├── merge_datasets.py        # Script to filter, map, and merge raw YOLO datasets
├── raw_datasets/            # Source datasets organized by category (gitignored)
├── test_videos/             # Held-out evaluation footage (city_traffic.mp4)
└── weights/                 # Trained YOLOv8 weights (best.pt)
