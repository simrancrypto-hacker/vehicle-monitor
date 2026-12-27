"""Batch script to detect and read license plates from still images."""

import argparse
import os
import cv2

import config
from plate_detector import crop_plate, detect_plates, load_plate_detector
from plate_reader import load_ocr_reader, preprocess_plate, read_plate_text
from plate_utils import (
    draw_plate_annotations,
    init_results_csv,
    process_plate_text,
    save_plate_result,
)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_image_files(folder_path):
    """Return sorted image filenames in the given directory."""
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Input image folder not found: {folder_path}")

    files = [
        name
        for name in sorted(os.listdir(folder_path))
        if os.path.splitext(name)[1].lower() in SUPPORTED_EXTENSIONS
    ]
    return files


def process_image(
    image_path,
    image_name,
    detector,
    reader,
    output_csv_path,
    crops_dir,
    annotated_dir,
):
    """Detect plates, run OCR, save crops, and write annotated output for one image."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"Skipping unreadable image: {image_name}")
        return

    detections = detect_plates(
        detector, image, conf_threshold=config.PLATE_CONFIDENCE_THRESHOLD
    )
    stem = os.path.splitext(image_name)[0]
    plate_annotations = []

    if not detections:
        save_plate_result(output_csv_path, image_name, "", "", False, 0.0)
    else:
        for idx, det in enumerate(detections, start=1):
            bbox = det["bbox"]
            crop = crop_plate(image, bbox)
            if crop is None:
                continue

            crop_filename = f"{stem}_plate_{idx}.jpg"
            crop_path = os.path.join(crops_dir, crop_filename)
            cv2.imwrite(crop_path, crop)

            processed_crop = preprocess_plate(
                crop, upscale_factor=config.PLATE_UPSCALE_FACTOR
            )
            raw_text, ocr_conf = read_plate_text(
                reader, processed_crop, allowlist=config.PLATE_OCR_ALLOWLIST
            )
            cleaned_text, valid_format, state_status = process_plate_text(raw_text)

            save_plate_result(
                output_csv_path,
                image_name,
                raw_text,
                cleaned_text,
                valid_format,
                ocr_conf,
                state_status=state_status,
            )
            plate_annotations.append((bbox, cleaned_text, valid_format))

    annotated = draw_plate_annotations(image, plate_annotations)
    annotated_path = os.path.join(annotated_dir, image_name)
    cv2.imwrite(annotated_path, annotated)


def run_batch(input_dir):
    """Process all images in input_dir and save plate crops, CSV results, and annotations."""
    output_csv_path = config.get_output_path(config.PLATE_OUTPUT_CSV_PATH)
    crops_dir = config.get_output_path(config.PLATE_CROPS_DIR)
    annotated_dir = config.get_output_path(config.PLATE_ANNOTATED_DIR)

    os.makedirs(crops_dir, exist_ok=True)
    os.makedirs(annotated_dir, exist_ok=True)
    init_results_csv(output_csv_path)

    image_files = list_image_files(input_dir)
    if not image_files:
        print(f"No images found in: {input_dir}")
        return

    detector = load_plate_detector(config.PLATE_MODEL_PATH)
    reader = load_ocr_reader(
        languages=config.PLATE_OCR_LANGUAGES,
        gpu=config.PLATE_OCR_GPU,
        model_dir=config.PLATE_OCR_MODEL_DIR,
    )

    for image_name in image_files:
        image_path = os.path.join(input_dir, image_name)
        process_image(
            image_path,
            image_name,
            detector,
            reader,
            output_csv_path,
            crops_dir,
            annotated_dir,
        )

    print(f"Processed {len(image_files)} images from {input_dir}.")
    print(f"Results CSV saved to: {output_csv_path}")
    print(f"Plate crops saved to: {crops_dir}")
    print(f"Annotated images saved to: {annotated_dir}")


def main():
    """Parse CLI arguments and run batch license plate reading."""
    parser = argparse.ArgumentParser(
        description="Detect and read license plates from a folder of images."
    )
    parser.add_argument(
        "--input-dir",
        default=config.PLATE_TESTS_DIR,
        help=f"Folder of input images (default: {config.PLATE_TESTS_DIR})",
    )
    args = parser.parse_args()
    run_batch(args.input_dir)


if __name__ == "__main__":
    main()
