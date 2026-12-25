"""YOLO-based license plate detection and cropping helpers."""

import os
from ultralytics import YOLO


def load_plate_detector(model_path):
    """Load the trained YOLO license plate detection model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Plate detector model not found at: {model_path}")
    return YOLO(model_path)


def detect_plates(model, image, conf_threshold=0.25):
    """Run plate detection on an image and return clamped bounding boxes."""
    img_h, img_w = image.shape[:2]
    results = model(image, conf=conf_threshold, verbose=False)

    detections = []
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return detections

    xyxy_list = boxes.xyxy.cpu().tolist()
    conf_list = boxes.conf.cpu().tolist()

    for bbox, conf in zip(xyxy_list, conf_list):
        x1, y1, x2, y2 = map(int, bbox)
        # Clamp coordinates to image boundaries
        x1 = max(0, min(x1, img_w))
        y1 = max(0, min(y1, img_h))
        x2 = max(0, min(x2, img_w))
        y2 = max(0, min(y2, img_h))

        if x2 > x1 and y2 > y1:
            detections.append({"bbox": (x1, y1, x2, y2), "confidence": float(conf)})

    return detections


def detect_plates_batch(model, images, conf_threshold=0.25, imgsz=320):
    """Run plate detection on a batch of vehicle crops and return clamped boxes per crop."""
    if not images:
        return []

    results = model(images, conf=conf_threshold, imgsz=imgsz, verbose=False)
    batch_detections = []

    for image, result in zip(images, results):
        img_h, img_w = image.shape[:2]
        detections = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy_list = boxes.xyxy.cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            for bbox, conf in zip(xyxy_list, conf_list):
                x1, y1, x2, y2 = map(int, bbox)
                x1 = max(0, min(x1, img_w))
                y1 = max(0, min(y1, img_h))
                x2 = max(0, min(x2, img_w))
                y2 = max(0, min(y2, img_h))
                if x2 > x1 and y2 > y1:
                    detections.append(
                        {"bbox": (x1, y1, x2, y2), "confidence": float(conf)}
                    )
        batch_detections.append(detections)

    return batch_detections


def crop_plate(image, bbox):
    """Crop a detected license plate region from the image."""
    x1, y1, x2, y2 = bbox
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop.copy()
