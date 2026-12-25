# Vehicle Monitor — Custom 5-Class Traffic Detection

A computer vision pipeline built with **YOLOv8** and **Python** for multi-class traffic detection tailored to Indian road conditions, specifically adding support for `auto_rickshaw` alongside standard vehicle categories.

![Vehicle Monitor Demo](demo.gif)

## Key Features
* **Custom 5-Class Detector:** Trained on `yolov8n.pt` to detect `car`, `motorcycle`, `auto_rickshaw`, `bus`, and `truck`.
* **Tracking & Counting:** Integrated **ByteTrack** for multi-object tracking and vehicle counting across frames.
* **Number Plate Detection & OCR:** Trained a `YOLOv8n` Indian number plate detector paired with **EasyOCR** and multi-frame voting to improve plate reading accuracy.
* **Dataset Engineering:** Merged and normalized multiple raw datasets (`merge_datasets.py`) with class mapping and filtering to ensure clean label alignment (skipping non-target classes such as license-plate-only sets).
* **Strict Held-Out Evaluation:** Benchmarked against the baseline pretrained COCO YOLOv8 detector across ~20 frames using a strictly held-out test video (`city_traffic.mp4`).
* **Colab T4 Training Pipeline:** Configured for reproducible training at `imgsz=960`, `batch=16`, and `epochs=80`.

## Results
| Task | Metric / Evaluation | Result |
| :--- | :--- | :--- |
| **Indian Plate Detector (`YOLOv8n`)** | mAP@50 | **0.987** |
| **Vehicle Counting (`YOLOv8 + ByteTrack`)** | Highway test video | **50 counted** (vs. 51–52 manual) |
| **5-Class Custom Detector** | Held-out test video | Evaluated vs. COCO baseline on `city_traffic.mp4` |

## Project Structure
```text
vehicle-monitor/
├── config.py                # Model paths and class name mappings
├── merge_datasets.py        # Script to filter, map, and merge raw YOLO datasets
├── demo.gif                 # 10-second output preview
├── requirements.txt         # Python dependencies
├── raw_datasets/            # Source datasets (gitignored)
├── test_videos/             # Held-out evaluation footage (gitignored)
└── weights/                 # Trained YOLOv8 weights (gitignored)
