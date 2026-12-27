"""Compare plate OCR results against ground truth and write an accuracy report."""

import argparse
import csv
import os
from collections import defaultdict

import config


def load_ground_truth(csv_path):
    """Load ground-truth (image_name, true_text) pairs from CSV."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Ground truth CSV not found: {csv_path}")

    entries = []
    with open(csv_path, mode="r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_name = row["image_name"].strip()
            true_text = row["true_text"].strip().upper()
            entries.append((image_name, true_text))
    return entries


def load_plate_results(csv_path):
    """Load predicted plate OCR rows grouped by image_name."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Results CSV not found: {csv_path}")

    grouped = defaultdict(list)
    with open(csv_path, mode="r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_name = row["image_name"].strip()
            grouped[image_name].append(
                {
                    "raw_text": row.get("raw_text", "").strip(),
                    "cleaned_text": row.get("cleaned_text", "").strip().upper(),
                    "valid_format": row.get("valid_format", "").strip().lower()
                    == "true",
                    "ocr_confidence": float(row.get("ocr_confidence") or 0.0),
                }
            )
    return grouped


def get_cropped_image_stems(crops_dir):
    """Return image stems that have at least one saved plate crop on disk."""
    if not crops_dir or not os.path.isdir(crops_dir):
        return None

    stems = set()
    for filename in os.listdir(crops_dir):
        # Crop filenames follow "<image_stem>_plate_<idx>.jpg"
        if "_plate_" in filename:
            stems.add(filename.split("_plate_")[0])
    return stems


def edit_distance(s1, s2):
    """Compute Levenshtein edit distance between two strings."""
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if not s2:
        return len(s1)

    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, start=1):
        curr_row = [i]
        for j, c2 in enumerate(s2, start=1):
            insert_cost = curr_row[j - 1] + 1
            delete_cost = prev_row[j] + 1
            replace_cost = prev_row[j - 1] + (0 if c1 == c2 else 1)
            curr_row.append(min(insert_cost, delete_cost, replace_cost))
        prev_row = curr_row

    return prev_row[-1]


def select_best_prediction(rows, true_text):
    """Pick the best matching prediction when an image has multiple rows."""
    if not rows:
        return None
    for row in rows:
        if row["cleaned_text"] == true_text:
            return row
    return min(
        rows,
        key=lambda r: (edit_distance(true_text, r["cleaned_text"]), -r["ocr_confidence"]),
    )


def evaluate_results(ground_truth, results_by_image, cropped_stems=None):
    """Compute exact-match, character-level, detection, and valid-format metrics."""
    total_images = len(ground_truth)
    exact_matches = 0
    detected_plates = 0
    non_empty_reads = 0
    valid_format_count = 0
    total_edits = 0
    total_max_chars = 0
    wrong_results = []

    for image_name, true_text in ground_truth:
        rows = results_by_image.get(image_name, [])
        pred = select_best_prediction(rows, true_text)

        read_text = pred["cleaned_text"] if pred else ""
        raw_text = pred["raw_text"] if pred else ""
        is_valid = pred["valid_format"] if pred else False

        # Detection: prefer saved plate crops if available, else non-empty OCR output
        stem = os.path.splitext(image_name)[0]
        if cropped_stems is not None:
            plate_found = stem in cropped_stems
        else:
            plate_found = bool(read_text or raw_text)

        if plate_found:
            detected_plates += 1
        if read_text:
            non_empty_reads += 1
        if is_valid:
            valid_format_count += 1

        if read_text == true_text:
            exact_matches += 1
        else:
            wrong_results.append((image_name, true_text, read_text))

        dist = edit_distance(true_text, read_text)
        total_edits += dist
        total_max_chars += max(len(true_text), len(read_text), 1)

    exact_accuracy = (exact_matches / total_images * 100.0) if total_images else 0.0
    char_accuracy = (
        (1.0 - total_edits / total_max_chars) * 100.0 if total_max_chars else 0.0
    )
    detection_rate = (detected_plates / total_images * 100.0) if total_images else 0.0
    non_empty_rate = (non_empty_reads / total_images * 100.0) if total_images else 0.0
    valid_format_rate = (
        (valid_format_count / total_images * 100.0) if total_images else 0.0
    )

    return {
        "total_images": total_images,
        "exact_matches": exact_matches,
        "exact_accuracy": exact_accuracy,
        "total_edits": total_edits,
        "total_max_chars": total_max_chars,
        "char_accuracy": char_accuracy,
        "detected_plates": detected_plates,
        "detection_rate": detection_rate,
        "non_empty_reads": non_empty_reads,
        "non_empty_rate": non_empty_rate,
        "valid_format_count": valid_format_count,
        "valid_format_rate": valid_format_rate,
        "wrong_results": wrong_results,
    }


def format_report(metrics):
    """Build a human-readable accuracy summary report."""
    lines = [
        "=== License Plate OCR Accuracy Report ===",
        f"Total ground-truth images: {metrics['total_images']}",
        "",
        "--- Correctness & Detection ---",
        (
            f"Exact-match accuracy:    {metrics['exact_matches']}/{metrics['total_images']} "
            f"({metrics['exact_accuracy']:.2f}%)"
        ),
        (
            f"Character-level accuracy:{metrics['char_accuracy']:7.2f}% "
            f"(edit distance {metrics['total_edits']} over {metrics['total_max_chars']} chars)"
        ),
        (
            f"Detection rate:          {metrics['detected_plates']}/{metrics['total_images']} "
            f"({metrics['detection_rate']:.2f}%)"
        ),
        (
            f"Non-empty OCR reads:     {metrics['non_empty_reads']}/{metrics['total_images']} "
            f"({metrics['non_empty_rate']:.2f}%)"
        ),
        "",
        "--- Format Validation (independent of correctness) ---",
        (
            f"Valid-format rate:       {metrics['valid_format_count']}/{metrics['total_images']} "
            f"({metrics['valid_format_rate']:.2f}%)"
        ),
        "",
        f"--- Wrong Results ({len(metrics['wrong_results'])}) ---",
    ]

    if not metrics["wrong_results"]:
        lines.append("None! All plates matched ground truth.")
    else:
        for image_name, true_text, read_text in metrics["wrong_results"]:
            shown_read = read_text if read_text else "<EMPTY>"
            lines.append(
                f"- {image_name} | true: {true_text} | read: {shown_read}"
            )

    return "\n".join(lines) + "\n"


def save_report(report_text, output_path):
    """Write the formatted report text to disk."""
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, mode="w", encoding="utf-8") as f:
        f.write(report_text)


def main():
    """Parse CLI arguments, evaluate plate results, print, and save the report."""
    default_results = config.get_output_path(config.PLATE_OUTPUT_CSV_PATH)
    default_crops = config.get_output_path(config.PLATE_CROPS_DIR)
    default_report = config.get_output_path(config.PLATE_ACCURACY_REPORT_PATH)

    parser = argparse.ArgumentParser(
        description="Compare plate OCR results against ground truth."
    )
    parser.add_argument(
        "--results",
        default=default_results,
        help=f"Predicted results CSV (default: {default_results})",
    )
    parser.add_argument(
        "--ground-truth",
        default=config.PLATE_GROUND_TRUTH_CSV_PATH,
        help=f"Ground truth CSV (default: {config.PLATE_GROUND_TRUTH_CSV_PATH})",
    )
    parser.add_argument(
        "--crops-dir",
        default=default_crops,
        help=f"Saved plate crops directory (default: {default_crops})",
    )
    parser.add_argument(
        "--output",
        default=default_report,
        help=f"Output report file path (default: {default_report})",
    )
    args = parser.parse_args()

    ground_truth = load_ground_truth(args.ground_truth)
    results_by_image = load_plate_results(args.results)
    cropped_stems = get_cropped_image_stems(args.crops_dir)

    metrics = evaluate_results(ground_truth, results_by_image, cropped_stems)
    report_text = format_report(metrics)

    save_report(report_text, args.output)
    print(report_text)
    print(f"Accuracy report saved to: {args.output}")


if __name__ == "__main__":
    main()
