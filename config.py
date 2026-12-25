"""Configuration settings for the vehicle monitoring system."""

# Input and output paths
VIDEO_PATH = "data/test.mp4"
OUTPUT_VIDEO_PATH = "output/annotated.mp4"
OUTPUT_CSV_PATH = "output/events.csv"

# YOLO model and tracker settings
MODEL_PATH = "yolov8n.pt"
TRACKER_CONFIG = "bytetrack.yaml"
CONFIDENCE_THRESHOLD = 0.25

# Horizontal counting line vertical position as a fraction of frame height (0.0 to 1.0)
LINE_POSITION = 0.75
COUNT_DIRECTION = "up"
FRAME_SKIP = 2

VEHICLE_DETECT_WIDTH = 1280
OUTPUT_VIDEO_WIDTH = 1920

PLATE_MIN_WIDTH_PX = 80
BLUR_PLATES_IN_OUTPUT = True
# Two-line speed estimation settings
LINE_A_POSITION = 0.5
LINE_B_POSITION = 0.7
REAL_DISTANCE_METERS = 10
SPEED_LIMIT_KMH = 60

# Speed line color in BGR (distinct from the red counting line)
SPEED_LINE_COLOR = (255, 255, 0)  # Cyan

# Performance settings
# FRAME_SKIP = 1 processes every frame; N > 1 processes every Nth frame.
FRAME_SKIP = 2
# RESIZE_WIDTH resizes frames to this width while keeping aspect ratio; set to None to disable.
RESIZE_WIDTH = 960

# Target COCO class IDs and display names
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# BGR colors per vehicle type for OpenCV drawing
CLASS_COLORS = {
    "car": (0, 255, 0),         # Green
    "motorcycle": (0, 165, 255), # Orange
    "bus": (255, 0, 255),       # Magenta
    "truck": (0, 255, 255),     # Yellow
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
PLATE_DETECTOR_IMGSZ = 320           # Inference size for vehicle crop plate detection
PLATE_MIN_WIDTH_PX = 60
PLATE_MIN_SHARPNESS = 50
PLATE_FRAME_INTERVAL = 2             # Run plate step every Nth processed frame
PLATE_MIN_READINGS = 3               # Valid readings required before displaying plate
PLATE_VOTE_MIN_SHARE = 0.50          # Mark character '?' when winning vote share < 50%
OUTPUT_PLATES_DIR = "output/plates"
OUTPUT_PLATES_FINAL_CSV_PATH = "output/plates_final.csv"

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
