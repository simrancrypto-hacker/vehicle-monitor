"""EasyOCR initialization, crop preprocessing, and configurable text reading."""

import os
import pathlib
import cv2
import easyocr
import numpy as np

import config
from plate_utils import process_plate_text


def load_ocr_reader(languages=None, gpu=False, model_dir=None):
    """Initialize EasyOCR on CPU by default."""
    kwargs = {"gpu": gpu}
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
        kwargs["model_storage_directory"] = model_dir
        kwargs["user_network_directory"] = model_dir
    return easyocr.Reader(languages or ["en"], **kwargs)


def deskew_plate(image):
    """Correct small horizontal tilts using detected image lines."""
    if image is None or image.size == 0:
        return image

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=30,
        minLineLength=max(10, image.shape[1] // 4),
        maxLineGap=10,
    )
    if lines is None:
        return image

    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) <= 15:
            angles.append(angle)

    if not angles:
        return image

    correction_angle = float(np.median(angles))
    if abs(correction_angle) < 1:
        return image

    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    matrix = cv2.getRotationMatrix2D(center, correction_angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def preprocess_plate(plate_crop, upscale_factor=3, use_deskew=None):
    """Add padding, optionally deskew, upscale, convert to grayscale, and apply CLAHE."""
    if plate_crop is None or plate_crop.size == 0:
        return None

    if use_deskew is None:
        use_deskew = config.PLATE_USE_DESKEW

    height, width = plate_crop.shape[:2]
    pad_y = max(5, int(height * 0.15))
    pad_x = max(5, int(width * 0.08))
    padded = cv2.copyMakeBorder(
        plate_crop, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE
    )

    corrected = deskew_plate(padded) if use_deskew else padded
    upscaled = cv2.resize(
        corrected,
        None,
        fx=upscale_factor,
        fy=upscale_factor,
        interpolation=cv2.INTER_CUBIC,
    )

    if len(upscaled.shape) == 3:
        gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    else:
        gray = upscaled

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def sort_ocr_detections(detections):
    """Sort OCR boxes from top to bottom and left to right."""
    if not detections:
        return []

    items = []
    heights = []
    for bbox, text, conf in detections:
        xs = [pt[0] for pt in bbox]
        ys = [pt[1] for pt in bbox]
        x_min = min(xs)
        y_center = (min(ys) + max(ys)) / 2.0
        box_height = max(1.0, max(ys) - min(ys))
        heights.append(box_height)
        items.append((y_center, x_min, text, float(conf), box_height))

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


def filter_detections_by_height(ordered_items, height_ratio=0.50):
    """Drop OCR pieces shorter than height_ratio of the tallest piece."""
    if not ordered_items:
        return []

    tallest = max(item[4] for item in ordered_items)
    filtered = [
        item
        for item in ordered_items
        if item[4] >= tallest * height_ratio and item[2].strip()
    ]
    return filtered if filtered else ordered_items


def get_raw_ocr_detections(
    reader, processed_crop, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
):
    """Run EasyOCR on normal and inverted crop images and return raw detections."""
    if processed_crop is None or processed_crop.size == 0:
        return []

    image_versions = [processed_crop, cv2.bitwise_not(processed_crop)]
    raw_sets = []
    for image in image_versions:
        detections = reader.readtext(
            image, allowlist=allowlist, detail=1, paragraph=False
        )
        raw_sets.append(detections or [])
    return raw_sets


def select_best_ocr_candidate(
    raw_detection_sets,
    use_pattern_search=None,
    use_height_filter=None,
    height_filter_ratio=None,
    relax_series_letters=None,
    use_extra_confusions=None,
    use_state_code_check=None,
):
    """Filter, join, score, and select the best OCR reading from detection sets."""
    if use_height_filter is None:
        use_height_filter = config.OCR_USE_HEIGHT_FILTER
    if height_filter_ratio is None:
        height_filter_ratio = config.OCR_HEIGHT_FILTER_RATIO

    candidates = []
    for detections in raw_detection_sets:
        ordered = sort_ocr_detections(detections)
        if not ordered:
            continue

        # S2: drop small non-plate text (such as dealer headers) before joining
        if use_height_filter:
            selected = filter_detections_by_height(ordered, height_filter_ratio)
        else:
            selected = ordered

        texts = [item[2].strip() for item in selected if item[2].strip()]
        confidences = [item[3] for item in selected if item[2].strip()]
        if not texts:
            continue

        raw_text = " ".join(texts)
        mean_confidence = sum(confidences) / len(confidences)

        _, is_valid, _ = process_plate_text(
            raw_text,
            use_pattern_search=use_pattern_search,
            relax_series_letters=relax_series_letters,
            use_extra_confusions=use_extra_confusions,
            use_state_code_check=use_state_code_check,
        )

        score = mean_confidence + (0.20 if is_valid else 0.0)
        candidates.append((score, raw_text, mean_confidence))

    if not candidates:
        return "", 0.0

    best = max(candidates, key=lambda item: item[0])
    return best[1], round(best[2], 4)


def read_plate_text(
    reader,
    processed_crop,
    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    use_pattern_search=None,
    use_height_filter=None,
    height_filter_ratio=None,
    relax_series_letters=None,
    use_extra_confusions=None,
    use_state_code_check=None,
):
    """Read normal and inverted plate crops and return the best raw text and confidence."""
    raw_sets = get_raw_ocr_detections(reader, processed_crop, allowlist=allowlist)
    return select_best_ocr_candidate(
        raw_sets,
        use_pattern_search=use_pattern_search,
        use_height_filter=use_height_filter,
        height_filter_ratio=height_filter_ratio,
        relax_series_letters=relax_series_letters,
        use_extra_confusions=use_extra_confusions,
        use_state_code_check=use_state_code_check,
    )


def load_fast_plate_ocr(model_dir=None):
    """Load the fast-plate-ocr ONNX recognizer on CPU."""
    from fast_plate_ocr.inference import hub, plate_recognizer

    target_dir = pathlib.Path(model_dir or config.FAST_PLATE_OCR_DIR)
    onnx_path = target_dir / "cct_s_v2_global.onnx"
    cfg_path = target_dir / "cct_s_v2_global_plate_config.yaml"

    if onnx_path.exists() and cfg_path.exists():
        return plate_recognizer.LicensePlateRecognizer(
            onnx_model_path=onnx_path,
            plate_config_path=cfg_path,
            device="cpu",
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    m_path, c_path = hub.download_model(
        model_name="cct-s-v2-global-model", save_directory=target_dir
    )
    return plate_recognizer.LicensePlateRecognizer(
        onnx_model_path=m_path,
        plate_config_path=c_path,
        device="cpu",
    )


def read_plate_with_fast_ocr(recognizer, plate_crop, use_deskew=None):
    """Read a single plate crop with fast-plate-ocr and return (raw_text, confidence)."""
    if plate_crop is None or plate_crop.size == 0:
        return "", 0.0

    if use_deskew is None:
        use_deskew = config.PLATE_USE_DESKEW

    plate_img = deskew_plate(plate_crop) if use_deskew else plate_crop
    color_mode = getattr(recognizer.config, "image_color_mode", "rgb")
    if color_mode == "grayscale":
        model_input = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    else:
        model_input = cv2.cvtColor(plate_img, cv2.COLOR_BGR2RGB)

    prediction = recognizer.run_one(model_input, return_confidence=True)
    raw_text = (prediction.plate or "").strip()
    if not raw_text:
        return "", 0.0

    if prediction.char_probs is not None and len(raw_text) > 0:
        slot_probs = prediction.char_probs[: len(raw_text)]
        mean_conf = float(np.mean(slot_probs)) if len(slot_probs) else 0.0
    else:
        mean_conf = 0.0
    return raw_text, round(mean_conf, 4)


def load_plate_ocr_engine(engine_name=None):
    """Load the configured OCR engine ('fast-plate-ocr' or 'easyocr')."""
    selected = (engine_name or config.PLATE_OCR_ENGINE).strip().lower()
    if selected == "easyocr":
        return "easyocr", load_ocr_reader(
            languages=config.PLATE_OCR_LANGUAGES,
            gpu=config.PLATE_OCR_GPU,
            model_dir=config.PLATE_OCR_MODEL_DIR,
        )
    if selected == "fast-plate-ocr":
        return "fast-plate-ocr", load_fast_plate_ocr(config.FAST_PLATE_OCR_DIR)
    raise ValueError(f"Unsupported PLATE_OCR_ENGINE: {engine_name}")


def read_plate_crop(engine_name, engine, plate_crop):
    """Run the selected OCR engine on a plate crop and return (raw_text, confidence)."""
    if engine_name == "easyocr":
        processed = preprocess_plate(
            plate_crop,
            upscale_factor=config.PLATE_UPSCALE_FACTOR,
            use_deskew=config.PLATE_USE_DESKEW,
        )
        return read_plate_text(
            engine, processed, allowlist=config.PLATE_OCR_ALLOWLIST
        )
    return read_plate_with_fast_ocr(engine, plate_crop)

