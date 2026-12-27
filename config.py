"""Configuration settings for the vehicle monitoring system."""

import os

# Input and output paths
VIDEO_PATH = "data/city_traffic.mp4"
OUTPUT_PREFIX = "city_fullS"  # Prefix for output files (e.g. "4k_test" -> "output/4k_test_annotated.mp4")
OUTPUT_VIDEO_PATH = "output/annotated.mp4"
OUTPUT_CSV_PATH = "output/events.csv"

# Video duration limit in seconds (None = process the entire video)
MAX_SECONDS = None

# YOLO model and tracker settings
MODEL_PATH = "yolov8n.pt"
TRACKER_CONFIG = "bytetrack.yaml"
CONFIDENCE_THRESHOLD = 0.25
VEHICLE_CLASS_SWITCH_MIN_LEAD = 3  # Readings lead required before switching displayed class

# Horizontal counting line vertical position as a fraction of frame height (0.0 to 1.0)
LINE_POSITION = 0.55
COUNT_DIRECTION = "up"

# Two-line speed estimation settings
SPEED_ENABLED = True
LINE_A_POSITION = 0.5
LINE_B_POSITION = 0.7
REAL_DISTANCE_METERS = 10
SPEED_LIMIT_KMH = 60

# Speed line color in BGR (distinct from the red counting line)
SPEED_LINE_COLOR = (255, 255, 0)  # Cyan

# Performance & resolution settings
# FRAME_SKIP = 1 processes every frame; N > 1 processes every Nth frame.
FRAME_SKIP = 2
# Legacy resize setting kept for compatibility
RESIZE_WIDTH = 1280
# Resize width for vehicle detection/tracking (boxes are scaled back to original frame)
VEHICLE_DETECT_WIDTH = 1280
# Output video width (scaled down for smaller files; None keeps original width)
OUTPUT_VIDEO_WIDTH = 1920

# Target COCO class IDs and display names
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# BGR colors per vehicle type for OpenCV drawing
CLASS_COLORS = {
    "car": (0, 255, 0),          # Green
    "motorcycle": (0, 165, 255), # Orange
    "bus": (255, 0, 255),        # Magenta
    "truck": (0, 255, 255),      # Yellow
}

# Plate detection and OCR settings
PLATE_MODEL_PATH = "models/plate_detector.pt"
PLATE_CONFIDENCE_THRESHOLD = 0.25
PLATE_TESTS_DIR = "data/plate_tests"
PLATE_GROUND_TRUTH_CSV_PATH = "data/plate_tests/ground_truth.csv"
PLATE_OUTPUT_CSV_PATH = "output/plate_results.csv"
PLATE_ACCURACY_REPORT_PATH = "output/accuracy_report.txt"
PLATE_CROPS_DIR = "output/plate_crops"
PLATE_ANNOTATED_DIR = "output/plate_annotated"
PLATE_UPSCALE_FACTOR = 3
PLATE_OCR_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
PLATE_OCR_LANGUAGES = ["en"]
PLATE_OCR_GPU = False
PLATE_OCR_MODEL_DIR = "models/easyocr"
FAST_PLATE_OCR_DIR = "models/fast_plate_ocr"

# Video plate reading settings
PLATE_OCR_ENGINE = "fast-plate-ocr"  # "fast-plate-ocr" or "easyocr"
PLATE_DETECT_IMGSZ = 320             # Inference size for vehicle crop plate detection
PLATE_DETECTOR_IMGSZ = PLATE_DETECT_IMGSZ
PLATE_MIN_VEHICLE_WIDTH_PX = 150     # Skip plate detector for vehicles narrower than this
PLATE_MIN_WIDTH_PX = 80
PLATE_MIN_SHARPNESS = 50
PLATE_CROP_PAD_X = 0.10              # Expand detected plate box by 10% width each side
PLATE_CROP_PAD_Y = 0.15              # Expand detected plate box by 15% height each side
PLATE_FRAME_INTERVAL = 2             # Run plate step every Nth processed frame
PLATE_MIN_READINGS = 3               # Valid readings required before displaying plate
PLATE_VOTE_MIN_SHARE = 0.50          # Mark character '?' when winning vote share < 50%
PLATE_STOP_WHEN_CONFIDENT = True     # Stop plate detector/OCR once track vote is confident
PLATE_CONFIDENT_MIN_READINGS = 5
PLATE_CONFIDENT_MIN_SHARE = 0.80
BLUR_PLATES_IN_OUTPUT = True         # Blur detected plates in annotated output video
OUTPUT_PLATES_DIR = "output/plates"
OUTPUT_PLATES_FINAL_CSV_PATH = "output/plates_final.csv"
PLATE_DEBUG = True                   # Enable per-track plate pipeline debug report
PLATE_DEBUG_CSV_PATH = "output/plate_debug.csv"
PLATE_DEBUG_DIR = "output/plate_debug"
PLATE_DEBUG_TOP_CROPS = 5
PLATE_MERGE_MAX_GAP_FRAMES = 60      # Max frame gap to merge tracks with matching plates
OUTPUT_VEHICLES_MERGED_CSV_PATH = "output/vehicles_merged.csv"

# Plate text cleaning & OCR experiment flags (S1-S5)
PLATE_USE_DESKEW = False            # S0b: deskew tilted plate crops before OCR
OCR_USE_PATTERN_SEARCH = True       # S1: extract best matching plate substring
OCR_USE_HEIGHT_FILTER = True        # S2: drop OCR pieces < 50% of tallest piece
OCR_HEIGHT_FILTER_RATIO = 0.50
OCR_RELAX_SERIES_LETTERS = True     # S3: allow 0 to 3 series letters
OCR_USE_EXTRA_CONFUSIONS = True     # S4: extra digit/letter confusion pairs
OCR_USE_STATE_CODE_CHECK = True     # S5: validate/fix 2-letter state code
PLATE_EXPERIMENTS_REPORT_PATH = "output/ocr_experiments.txt"
PLATE_ENGINES_REPORT_PATH = "output/ocr_engines.txt"


def get_output_path(path, prefix=None):
    """Apply OUTPUT_PREFIX to the filename portion of an output path."""
    active_prefix = OUTPUT_PREFIX if prefix is None else prefix
    if not active_prefix:
        return path

    normalized = (
        active_prefix if active_prefix.endswith(("_", "-")) else f"{active_prefix}_"
    )
    directory, filename = os.path.split(path)
    if filename.startswith(normalized):
        return path
    return os.path.join(directory, f"{normalized}{filename}")
