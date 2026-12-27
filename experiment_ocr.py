"""Run OCR cleaning experiments (S0-S5) and compare OCR engines on cached crops."""

import os
import pathlib
import time
import cv2

import config
from compare_results import edit_distance, load_ground_truth
from plate_detector import crop_plate, detect_plates, load_plate_detector
from plate_reader import (
    deskew_plate,
    filter_detections_by_height,
    get_raw_ocr_detections,
    load_ocr_reader,
    preprocess_plate,
    select_best_ocr_candidate,
    sort_ocr_detections,
)
from plate_utils import process_plate_text


EXPERIMENT_STEPS = [
    (
        "S0",
        "Baseline",
        {
            "use_pattern_search": False,
            "use_height_filter": False,
            "relax_series_letters": False,
            "use_extra_confusions": False,
            "use_state_code_check": False,
        },
    ),
    (
        "S1",
        "+ Pattern search",
        {
            "use_pattern_search": True,
            "use_height_filter": False,
            "relax_series_letters": False,
            "use_extra_confusions": False,
            "use_state_code_check": False,
        },
    ),
    (
        "S2",
        "+ Height filter (50%)",
        {
            "use_pattern_search": True,
            "use_height_filter": True,
            "relax_series_letters": False,
            "use_extra_confusions": False,
            "use_state_code_check": False,
        },
    ),
    (
        "S3",
        "+ Relax pattern (0-3 letters)",
        {
            "use_pattern_search": True,
            "use_height_filter": True,
            "relax_series_letters": True,
            "use_extra_confusions": False,
            "use_state_code_check": False,
        },
    ),
    (
        "S4",
        "+ Extra confusion pairs",
        {
            "use_pattern_search": True,
            "use_height_filter": True,
            "relax_series_letters": True,
            "use_extra_confusions": True,
            "use_state_code_check": False,
        },
    ),
    (
        "S5",
        "+ State code check",
        {
            "use_pattern_search": True,
            "use_height_filter": True,
            "relax_series_letters": True,
            "use_extra_confusions": True,
            "use_state_code_check": True,
        },
    ),
]


def load_cached_plate_crops(ground_truth, input_dir, crops_dir):
    """Load saved plate crops from disk, or detect and crop missing images once."""
    cached_crops = {}
    detector = None

    for image_name, _ in ground_truth:
        stem = os.path.splitext(image_name)[0]
        crops = []

        if os.path.isdir(crops_dir):
            crop_files = sorted(
                name
                for name in os.listdir(crops_dir)
                if name.startswith(f"{stem}_plate_") and name.lower().endswith(".jpg")
            )
            for crop_file in crop_files:
                crop_img = cv2.imread(os.path.join(crops_dir, crop_file))
                if crop_img is not None and crop_img.size > 0:
                    crops.append(crop_img)

        if not crops:
            image_path = os.path.join(input_dir, image_name)
            image = cv2.imread(image_path)
            if image is not None:
                if detector is None:
                    detector = load_plate_detector(config.PLATE_MODEL_PATH)
                detections = detect_plates(
                    detector, image, conf_threshold=config.PLATE_CONFIDENCE_THRESHOLD
                )
                for det in detections:
                    crop_img = crop_plate(image, det["bbox"])
                    if crop_img is not None:
                        crops.append(crop_img)

        cached_crops[image_name] = crops

    return cached_crops


def collect_easyocr_detections(ground_truth, cached_crops, reader, use_deskew):
    """Run EasyOCR once per cached crop and record inference time per plate."""
    cached = {}
    total_time_s = 0.0
    total_plates = 0

    for image_name, _ in ground_truth:
        plate_raw_sets = []
        for crop in cached_crops.get(image_name, []):
            t0 = time.perf_counter()
            processed = preprocess_plate(
                crop,
                upscale_factor=config.PLATE_UPSCALE_FACTOR,
                use_deskew=use_deskew,
            )
            raw_sets = get_raw_ocr_detections(
                reader, processed, allowlist=config.PLATE_OCR_ALLOWLIST
            )
            total_time_s += time.perf_counter() - t0
            total_plates += 1
            plate_raw_sets.append(raw_sets)

        cached[image_name] = plate_raw_sets

    avg_ms = (total_time_s / total_plates * 1000.0) if total_plates else 0.0
    return cached, avg_ms


def evaluate_step(ground_truth, cached_detections, flags):
    """Evaluate exact-match, character accuracy, and valid-format rate for one step."""
    total_images = len(ground_truth)
    exact_matches = 0
    valid_formats = 0
    uncertain_count = 0
    total_edits = 0
    total_max_chars = 0
    predictions = {}

    for image_name, true_text in ground_truth:
        plate_raw_sets = cached_detections.get(image_name, [])

        best_pred = ""
        best_valid = False
        best_status = "invalid"
        best_dist = None

        for raw_sets in plate_raw_sets:
            raw_text, _ = select_best_ocr_candidate(
                raw_sets,
                use_pattern_search=flags["use_pattern_search"],
                use_height_filter=flags["use_height_filter"],
                height_filter_ratio=config.OCR_HEIGHT_FILTER_RATIO,
                relax_series_letters=flags["relax_series_letters"],
                use_extra_confusions=flags["use_extra_confusions"],
                use_state_code_check=flags["use_state_code_check"],
            )
            cleaned_text, valid_format, state_status = process_plate_text(
                raw_text,
                use_pattern_search=flags["use_pattern_search"],
                relax_series_letters=flags["relax_series_letters"],
                use_extra_confusions=flags["use_extra_confusions"],
                use_state_code_check=flags["use_state_code_check"],
            )
            dist = edit_distance(true_text, cleaned_text)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_pred = cleaned_text
                best_valid = valid_format
                best_status = state_status

        predictions[image_name] = best_pred
        if best_pred == true_text:
            exact_matches += 1
        if best_valid:
            valid_formats += 1
        if best_status == "uncertain":
            uncertain_count += 1

        dist = edit_distance(true_text, best_pred)
        total_edits += dist
        total_max_chars += max(len(true_text), len(best_pred), 1)

    exact_pct = (exact_matches / total_images * 100.0) if total_images else 0.0
    char_pct = (1.0 - total_edits / total_max_chars) * 100.0 if total_max_chars else 0.0
    valid_pct = (valid_formats / total_images * 100.0) if total_images else 0.0

    return {
        "total_images": total_images,
        "exact_matches": exact_matches,
        "exact_pct": exact_pct,
        "char_pct": char_pct,
        "total_edits": total_edits,
        "total_max_chars": total_max_chars,
        "valid_formats": valid_formats,
        "valid_pct": valid_pct,
        "uncertain_count": uncertain_count,
        "predictions": predictions,
    }


def evaluate_predictions(ground_truth, predictions_by_image):
    """Compute exact-match and character-level accuracy from final predictions."""
    total_images = len(ground_truth)
    exact_matches = 0
    total_edits = 0
    total_max_chars = 0
    correct_items = set()

    for image_name, true_text in ground_truth:
        pred = predictions_by_image.get(image_name, "")
        if pred == true_text:
            exact_matches += 1
            correct_items.add((image_name, true_text))
        total_edits += edit_distance(true_text, pred)
        total_max_chars += max(len(true_text), len(pred), 1)

    exact_pct = (exact_matches / total_images * 100.0) if total_images else 0.0
    char_pct = (1.0 - total_edits / total_max_chars) * 100.0 if total_max_chars else 0.0
    return {
        "total_images": total_images,
        "exact_matches": exact_matches,
        "exact_pct": exact_pct,
        "char_pct": char_pct,
        "correct_items": correct_items,
    }


def run_paddleocr_engine(ground_truth, cached_crops, best_deskew, s5_flags):
    """Evaluate PaddleOCR (CPU, English) if installed; return None and reason if missing."""
    try:
        from paddleocr import PaddleOCR
    except Exception as exc:
        reason = f"PaddleOCR not installed ({exc})"
        print(f"Skipping PaddleOCR: {reason}")
        return None, reason

    ocr = PaddleOCR(use_angle_cls=True, lang="en", use_gpu=False, show_log=False)
    predictions = {}
    total_time_s = 0.0
    total_plates = 0

    for image_name, true_text in ground_truth:
        best_pred = ""
        best_dist = None

        for crop in cached_crops.get(image_name, []):
            t0 = time.perf_counter()
            processed = preprocess_plate(
                crop,
                upscale_factor=config.PLATE_UPSCALE_FACTOR,
                use_deskew=best_deskew,
            )
            img_rgb = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
            res = ocr.ocr(img_rgb, cls=True)

            detections = []
            if res and res[0]:
                for entry in res[0]:
                    bbox, (text, conf) = entry[0], entry[1]
                    detections.append((bbox, text, conf))

            ordered = sort_ocr_detections(detections)
            if s5_flags["use_height_filter"]:
                ordered = filter_detections_by_height(
                    ordered, config.OCR_HEIGHT_FILTER_RATIO
                )
            raw_text = " ".join(item[2].strip() for item in ordered if item[2].strip())
            cleaned_text, _, _ = process_plate_text(
                raw_text,
                use_pattern_search=s5_flags["use_pattern_search"],
                relax_series_letters=s5_flags["relax_series_letters"],
                use_extra_confusions=s5_flags["use_extra_confusions"],
                use_state_code_check=s5_flags["use_state_code_check"],
            )
            total_time_s += time.perf_counter() - t0
            total_plates += 1

            dist = edit_distance(true_text, cleaned_text)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_pred = cleaned_text

        predictions[image_name] = best_pred

    avg_ms = (total_time_s / total_plates * 1000.0) if total_plates else 0.0
    metrics = evaluate_predictions(ground_truth, predictions)
    metrics["avg_ms"] = avg_ms
    return metrics, None


def run_fast_plate_ocr_engine(ground_truth, cached_crops, best_deskew, s5_flags):
    """Evaluate fast-plate-ocr on cached crops if installed; return None if unavailable."""
    try:
        from fast_plate_ocr.inference import hub, plate_recognizer
    except Exception as exc:
        reason = f"fast-plate-ocr not available ({exc})"
        print(f"Skipping fast-plate-ocr: {reason}")
        return None, reason

    model_dir = pathlib.Path(config.FAST_PLATE_OCR_DIR)
    onnx_path = model_dir / "cct_s_v2_global.onnx"
    cfg_path = model_dir / "cct_s_v2_global_plate_config.yaml"

    try:
        if onnx_path.exists() and cfg_path.exists():
            recognizer = plate_recognizer.LicensePlateRecognizer(
                onnx_model_path=onnx_path,
                plate_config_path=cfg_path,
                device="cpu",
            )
        else:
            model_dir.mkdir(parents=True, exist_ok=True)
            m_path, c_path = hub.download_model(
                model_name="cct-s-v2-global-model", save_directory=model_dir
            )
            recognizer = plate_recognizer.LicensePlateRecognizer(
                onnx_model_path=m_path,
                plate_config_path=c_path,
                device="cpu",
            )
    except Exception as exc:
        reason = f"failed to load fast-plate-ocr model ({exc})"
        print(f"Skipping fast-plate-ocr: {reason}")
        return None, reason

    predictions = {}
    total_time_s = 0.0
    total_plates = 0
    color_mode = getattr(recognizer.config, "image_color_mode", "rgb")

    for image_name, true_text in ground_truth:
        best_pred = ""
        best_dist = None

        for crop in cached_crops.get(image_name, []):
            t0 = time.perf_counter()
            plate_img = deskew_plate(crop) if best_deskew else crop
            if color_mode == "grayscale":
                model_input = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
            else:
                model_input = cv2.cvtColor(plate_img, cv2.COLOR_BGR2RGB)

            prediction = recognizer.run_one(model_input, return_confidence=False)
            raw_text = prediction.plate or ""
            cleaned_text, _, _ = process_plate_text(
                raw_text,
                use_pattern_search=s5_flags["use_pattern_search"],
                relax_series_letters=s5_flags["relax_series_letters"],
                use_extra_confusions=s5_flags["use_extra_confusions"],
                use_state_code_check=s5_flags["use_state_code_check"],
            )
            total_time_s += time.perf_counter() - t0
            total_plates += 1

            dist = edit_distance(true_text, cleaned_text)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_pred = cleaned_text

        predictions[image_name] = best_pred

    avg_ms = (total_time_s / total_plates * 1000.0) if total_plates else 0.0
    metrics = evaluate_predictions(ground_truth, predictions)
    metrics["avg_ms"] = avg_ms
    return metrics, None


def format_experiment_table(results, winner_note):
    """Format cumulative experiment results as an aligned text table."""
    lines = [
        "=== Cumulative OCR Cleaning Experiments (S0, S0b, S1-S5) ===",
        f"Dataset: {config.PLATE_GROUND_TRUTH_CSV_PATH} ({results[0][2]['total_images']} images)",
        winner_note,
        "",
        f"{'Step':<5} {'Configuration':<32} {'Exact Match':<16} {'Char Acc':<10} {'Valid Format':<16} {'Uncertain':<10}",
        "-" * 94,
    ]

    for step_id, label, metrics in results:
        exact_col = f"{metrics['exact_matches']}/{metrics['total_images']} ({metrics['exact_pct']:.2f}%)"
        char_col = f"{metrics['char_pct']:.2f}%"
        valid_col = f"{metrics['valid_formats']}/{metrics['total_images']} ({metrics['valid_pct']:.2f}%)"
        uncertain_col = str(metrics["uncertain_count"])
        lines.append(
            f"{step_id:<5} {label:<32} {exact_col:<16} {char_col:<10} {valid_col:<16} {uncertain_col:<10}"
        )

    return "\n".join(lines) + "\n"


def format_engines_report(engine_entries, skipped_engines, total_images, best_deskew):
    """Format OCR engine comparison table and unique-correct lists."""
    lines = [
        "=== OCR Engine Comparison (S5 Cleaning Pipeline) ===",
        f"Dataset: {config.PLATE_GROUND_TRUTH_CSV_PATH} ({total_images} images)",
        f"Deskew setting: PLATE_USE_DESKEW={best_deskew}",
        "",
        f"{'Engine':<22} {'Exact Match':<18} {'Char Acc':<12} {'Avg Time / Plate':<18}",
        "-" * 72,
    ]

    for name, metrics in engine_entries:
        exact_col = f"{metrics['exact_matches']}/{metrics['total_images']} ({metrics['exact_pct']:.2f}%)"
        char_col = f"{metrics['char_pct']:.2f}%"
        time_col = f"{metrics['avg_ms']:.2f} ms"
        lines.append(f"{name:<22} {exact_col:<18} {char_col:<12} {time_col:<18}")

    if skipped_engines:
        lines.append("")
        lines.append("--- Skipped Engines ---")
        for name, reason in skipped_engines:
            lines.append(f"- {name}: {reason}")

    lines.append("")
    lines.append("--- Plates Right Only By This Engine ---")
    for name, metrics in engine_entries:
        others_correct = set()
        for other_name, other_metrics in engine_entries:
            if other_name != name:
                others_correct |= other_metrics["correct_items"]

        unique_correct = sorted(metrics["correct_items"] - others_correct)
        lines.append(f"{name} ({len(unique_correct)}):")
        if not unique_correct:
            lines.append("  None")
        else:
            for image_name, true_text in unique_correct:
                lines.append(f"  - {image_name} ({true_text})")

    return "\n".join(lines) + "\n"


def save_report(report_text, output_path):
    """Save report text to disk."""
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, mode="w", encoding="utf-8") as f:
        f.write(report_text)


def main():
    """Run S0-S5 cleaning experiments and compare OCR engines on cached plate crops."""
    experiments_report_path = config.get_output_path(config.PLATE_EXPERIMENTS_REPORT_PATH)
    engines_report_path = config.get_output_path(config.PLATE_ENGINES_REPORT_PATH)
    crops_dir = config.get_output_path(config.PLATE_CROPS_DIR)
    if not os.path.isdir(crops_dir):
        crops_dir = config.PLATE_CROPS_DIR

    ground_truth = load_ground_truth(config.PLATE_GROUND_TRUTH_CSV_PATH)
    cached_crops = load_cached_plate_crops(
        ground_truth, config.PLATE_TESTS_DIR, crops_dir
    )
    reader = load_ocr_reader(
        languages=config.PLATE_OCR_LANGUAGES,
        gpu=config.PLATE_OCR_GPU,
        model_dir=config.PLATE_OCR_MODEL_DIR,
    )

    cached_no_deskew, no_deskew_avg_ms = collect_easyocr_detections(
        ground_truth, cached_crops, reader, use_deskew=False
    )
    cached_with_deskew, with_deskew_avg_ms = collect_easyocr_detections(
        ground_truth, cached_crops, reader, use_deskew=True
    )

    baseline_flags = EXPERIMENT_STEPS[0][2]
    s0_metrics = evaluate_step(ground_truth, cached_no_deskew, baseline_flags)
    s0b_metrics = evaluate_step(ground_truth, cached_with_deskew, baseline_flags)

    s0_score = (s0_metrics["exact_matches"], s0_metrics["char_pct"])
    s0b_score = (s0b_metrics["exact_matches"], s0b_metrics["char_pct"])
    if s0b_score >= s0_score:
        best_deskew = True
        best_cached = cached_with_deskew
        easyocr_avg_ms = with_deskew_avg_ms
        winner_note = "S1-S5 base: S0b (with deskew, PLATE_USE_DESKEW=True)"
    else:
        best_deskew = False
        best_cached = cached_no_deskew
        easyocr_avg_ms = no_deskew_avg_ms
        winner_note = "S1-S5 base: S0 (no deskew, PLATE_USE_DESKEW=False)"

    results = [
        ("S0", "Baseline (no deskew)", s0_metrics),
        ("S0b", "Baseline (with deskew)", s0b_metrics),
    ]
    for step_id, label, flags in EXPERIMENT_STEPS[1:]:
        metrics = evaluate_step(ground_truth, best_cached, flags)
        results.append((step_id, label, metrics))

    cleaning_report = format_experiment_table(results, winner_note)
    save_report(cleaning_report, experiments_report_path)
    print(cleaning_report)

    # Compare OCR engines using S5 cleaning and best_deskew
    s5_flags = EXPERIMENT_STEPS[-1][2]
    s5_predictions = results[-1][2]["predictions"]
    easyocr_metrics = evaluate_predictions(ground_truth, s5_predictions)
    easyocr_metrics["avg_ms"] = easyocr_avg_ms

    engine_entries = [("EasyOCR", easyocr_metrics)]
    skipped_engines = []

    paddle_metrics, paddle_skip = run_paddleocr_engine(
        ground_truth, cached_crops, best_deskew, s5_flags
    )
    if paddle_metrics is not None:
        engine_entries.append(("PaddleOCR", paddle_metrics))
    else:
        skipped_engines.append(("PaddleOCR", paddle_skip))

    fast_metrics, fast_skip = run_fast_plate_ocr_engine(
        ground_truth, cached_crops, best_deskew, s5_flags
    )
    if fast_metrics is not None:
        engine_entries.append(("fast-plate-ocr", fast_metrics))
    else:
        skipped_engines.append(("fast-plate-ocr", fast_skip))

    engines_report = format_engines_report(
        engine_entries, skipped_engines, len(ground_truth), best_deskew
    )
    save_report(engines_report, engines_report_path)
    print(engines_report)
    print(f"Saved engine comparison to: {engines_report_path}")


if __name__ == "__main__":
    main()
