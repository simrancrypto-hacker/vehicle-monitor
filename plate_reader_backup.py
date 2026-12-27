"""EasyOCR initialization, crop preprocessing, and text reading helpers."""

import os
import cv2
import easyocr


def load_ocr_reader(languages=None, gpu=False, model_dir=None):
    """Initialize an EasyOCR reader on CPU by default."""
    kwargs = {"gpu": gpu}
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
        kwargs["model_storage_directory"] = model_dir
        kwargs["user_network_directory"] = model_dir
    return easyocr.Reader(languages or ["en"], **kwargs)


def preprocess_plate(plate_crop, upscale_factor=3):
    """Upscale the plate crop, convert to grayscale, and apply CLAHE contrast."""
    upscaled = cv2.resize(
        plate_crop,
        None,
        fx=upscale_factor,
        fy=upscale_factor,
        interpolation=cv2.INTER_CUBIC,
    )

    if len(upscaled.shape) == 3:
        gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    else:
        gray = upscaled

    # Enhance local character contrast with CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def sort_ocr_detections(detections):
    """Sort EasyOCR boxes in top-to-bottom, left-to-right reading order."""
    if not detections:
        return []

    items = []
    heights = []
    for bbox, text, conf in detections:
        xs = [pt[0] for pt in bbox]
        ys = [pt[1] for pt in bbox]
        x_min = min(xs)
        y_center = (min(ys) + max(ys)) / 2.0
        heights.append(max(1.0, max(ys) - min(ys)))
        items.append((y_center, x_min, text, float(conf)))

    # Group boxes into text lines using half the median box height as threshold
    median_h = sorted(heights)[len(heights) // 2]
    line_threshold = median_h * 0.5

    items.sort(key=lambda item: item[0])
    lines = []
    for item in items:
        if not lines or abs(item[0] - lines[-1][0][0]) > line_threshold:
            lines.append([item])
        else:
            lines[-1].append(item)

    ordered = []
    for line in lines:
        line.sort(key=lambda item: item[1])
        ordered.extend(line)
    return ordered


def read_plate_text(reader, processed_crop, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"):
    """Read alphanumeric plate text and compute mean OCR confidence."""
    detections = reader.readtext(processed_crop, allowlist=allowlist)
    if not detections:
        return "", 0.0

    ordered = sort_ocr_detections(detections)
    texts = [item[2].strip() for item in ordered if item[2].strip()]
    confs = [item[3] for item in ordered if item[2].strip()]

    if not texts:
        return "", 0.0

    raw_text = " ".join(texts)
    mean_conf = sum(confs) / len(confs)
    return raw_text, round(mean_conf, 4)
