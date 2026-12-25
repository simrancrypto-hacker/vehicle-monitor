"""Vehicle detection, tracking, speed estimation, and plate reading using YOLOv8."""

import csv
import os
import time
import cv2
from ultralytics import YOLO

import config
from plate_detector import crop_plate, detect_plates_batch, load_plate_detector
from plate_reader import load_plate_ocr_engine, read_plate_crop
from plate_utils import clean_for_voting, vote_plate_readings


def compute_scaled_size(orig_width, orig_height, target_width):
    """Compute proportional (width, height) scaled down to target_width if smaller."""
    if target_width and orig_width > target_width:
        scale = target_width / orig_width
        return int(target_width), max(1, int(round(orig_height * scale)))
    return int(orig_width), int(orig_height)


def load_video(video_path):
    """Open the video file and return capture handle, fps, and original dimensions."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cap, fps, orig_width, orig_height


def detect_and_track(model, detect_frame, conf_threshold, vehicle_classes, orig_size):
    """Run YOLO + ByteTrack on detect_frame and scale boxes back to orig_size."""
    results = model.track(
        detect_frame,
        persist=True,
        tracker=config.TRACKER_CONFIG,
        conf=conf_threshold,
        classes=list(vehicle_classes.keys()),
        verbose=False,
    )

    tracks = []
    boxes = results[0].boxes
    if boxes is None or boxes.id is None:
        return tracks

    detect_h, detect_w = detect_frame.shape[:2]
    orig_w, orig_h = orig_size
    scale_x = orig_w / detect_w if detect_w > 0 else 1.0
    scale_y = orig_h / detect_h if detect_h > 0 else 1.0

    xyxy_list = boxes.xyxy.cpu().tolist()
    cls_list = boxes.cls.int().cpu().tolist()
    id_list = boxes.id.int().cpu().tolist()

    for bbox, cls_id, track_id in zip(xyxy_list, cls_list, id_list):
        vehicle_type = vehicle_classes.get(cls_id)
        if vehicle_type is None:
            continue

        x1, y1, x2, y2 = bbox
        ox1 = max(0, min(int(round(x1 * scale_x)), orig_w))
        oy1 = max(0, min(int(round(y1 * scale_y)), orig_h))
        ox2 = max(0, min(int(round(x2 * scale_x)), orig_w))
        oy2 = max(0, min(int(round(y2 * scale_y)), orig_h))
        if ox2 <= ox1 or oy2 <= oy1:
            continue

        cx = (ox1 + ox2) / 2.0
        cy = (oy1 + oy2) / 2.0
        tracks.append(
            {
                "track_id": track_id,
                "vehicle_type": vehicle_type,
                "bbox": (ox1, oy1, ox2, oy2),
                "center": (cx, cy),
            }
        )

    return tracks


def check_line_crossing(
    tracks, line_y, previous_y, counted_ids, count_direction="both"
):
    """Detect vehicles crossing line_y in count_direction ('up', 'down', or 'both')."""
    if count_direction not in ("up", "down", "both"):
        raise ValueError(
            f"Invalid COUNT_DIRECTION '{count_direction}'. Must be 'up', 'down', or 'both'."
        )

    events = []
    for track in tracks:
        track_id = track["track_id"]
        vehicle_type = track["vehicle_type"]
        curr_y = track["center"][1]

        if track_id in previous_y and track_id not in counted_ids:
            prev_y = previous_y[track_id]
            direction = None

            if prev_y < line_y <= curr_y:
                direction = "down"
            elif prev_y > line_y >= curr_y:
                direction = "up"

            if direction is not None and (
                count_direction == "both" or direction == count_direction
            ):
                counted_ids.add(track_id)
                events.append((track_id, vehicle_type, direction))

        previous_y[track_id] = curr_y

    return events


def check_speed_crossings(
    tracks,
    line_a_y,
    line_b_y,
    speed_previous_y,
    line_a_times,
    speeds,
    timestamp_seconds,
    real_distance_meters,
):
    """Record LINE_A and LINE_B downward crossing timestamps and compute speed in km/h."""
    newly_measured = []

    for track in tracks:
        track_id = track["track_id"]
        curr_y = track["center"][1]

        if track_id in speed_previous_y:
            prev_y = speed_previous_y[track_id]

            if track_id not in line_a_times and prev_y < line_a_y <= curr_y:
                line_a_times[track_id] = timestamp_seconds

            if (
                track_id in line_a_times
                and track_id not in speeds
                and prev_y < line_b_y <= curr_y
            ):
                time_diff = timestamp_seconds - line_a_times[track_id]
                if time_diff > 0:
                    speed_kmh = (real_distance_meters / time_diff) * 3.6
                    speeds[track_id] = speed_kmh
                    newly_measured.append((track_id, speed_kmh))

        speed_previous_y[track_id] = curr_y

    return newly_measured


def compute_sharpness(image):
    """Return Laplacian variance as a blur/sharpness score."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_track_confident(track_id, plate_votes):
    """Return True if track_id already has enough valid readings and high vote share."""
    plate_text, vote_share, valid_count = plate_votes.get(track_id, ("", 0.0, 0))
    return (
        bool(plate_text)
        and valid_count >= config.PLATE_CONFIDENT_MIN_READINGS
        and vote_share >= config.PLATE_CONFIDENT_MIN_SHARE
    )


def crop_lower_vehicle_region(frame, bbox, lower_fraction=0.60):
    """Return the lower fraction of a vehicle box in frame and its top y-offset."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    vx1 = max(0, min(int(x1), w))
    vy1 = max(0, min(int(y1), h))
    vx2 = max(0, min(int(x2), w))
    vy2 = max(0, min(int(y2), h))
    if vx2 <= vx1 or vy2 <= vy1:
        return None, 0

    vh = vy2 - vy1
    lower_y1 = vy1 + int(vh * (1.0 - lower_fraction))
    if vy2 <= lower_y1:
        return None, 0
    return frame[lower_y1:vy2, vx1:vx2], lower_y1


def process_vehicle_plates(
    orig_frame,
    tracks,
    plate_model,
    ocr_engine_name,
    ocr_engine,
    frame_number,
    plate_readings,
    best_sharpness,
    plate_votes,
    last_rel_plate_boxes,
    plates_dir,
):
    """Detect plates in lower 60% of eligible full-res vehicle crops and update votes."""
    plate_detect_t0 = time.perf_counter()
    eligible = []
    frame_plate_boxes = []

    for track in tracks:
        track_id = track["track_id"]

        # Skip detector and OCR once the track's plate vote is already confident
        if config.PLATE_STOP_WHEN_CONFIDENT and is_track_confident(track_id, plate_votes):
            frame_plate_boxes.extend(
                get_projected_plate_boxes([track], last_rel_plate_boxes)
            )
            continue

        vx1, _, vx2, _ = track["bbox"]
        if (vx2 - vx1) < config.PLATE_MIN_VEHICLE_WIDTH_PX:
            last_rel_plate_boxes.pop(track_id, None)
            continue

        lower_crop, lower_y1 = crop_lower_vehicle_region(orig_frame, track["bbox"], 0.60)
        if lower_crop is None:
            last_rel_plate_boxes.pop(track_id, None)
            continue

        eligible.append((track, lower_crop, lower_y1))

    ocr_candidates = []
    plate_detector_calls = 0

    if eligible:
        eligible_crops = [item[1] for item in eligible]
        batch_detections = detect_plates_batch(
            plate_model,
            eligible_crops,
            conf_threshold=config.PLATE_CONFIDENCE_THRESHOLD,
            imgsz=config.PLATE_DETECT_IMGSZ,
        )
        plate_detector_calls = 1

        for (track, lower_crop, lower_y1), detections in zip(
            eligible, batch_detections
        ):
            track_id = track["track_id"]
            if not detections:
                last_rel_plate_boxes.pop(track_id, None)
                continue

            best_det = max(detections, key=lambda d: d["confidence"])
            px1, py1, px2, py2 = best_det["bbox"]
            vx1, vy1, vx2, vy2 = track["bbox"]
            vw = max(1, vx2 - vx1)
            vh = max(1, vy2 - vy1)

            # Map plate box from lower-60% crop back to original frame coordinates
            global_box = (vx1 + px1, lower_y1 + py1, vx1 + px2, lower_y1 + py2)
            frame_plate_boxes.append(global_box)
            last_rel_plate_boxes[track_id] = (
                px1 / vw,
                (lower_y1 - vy1 + py1) / vh,
                px2 / vw,
                (lower_y1 - vy1 + py2) / vh,
            )

            plate_crop = crop_plate(lower_crop, best_det["bbox"])
            if plate_crop is None:
                continue

            crop_width = plate_crop.shape[1]
            sharpness = compute_sharpness(plate_crop)
            if (
                crop_width < config.PLATE_MIN_WIDTH_PX
                or sharpness < config.PLATE_MIN_SHARPNESS
            ):
                continue

            ocr_candidates.append((track_id, plate_crop, sharpness))

    plate_detect_dt = time.perf_counter() - plate_detect_t0

    ocr_t0 = time.perf_counter()
    for track_id, plate_crop, sharpness in ocr_candidates:
        raw_text, ocr_conf = read_plate_crop(ocr_engine_name, ocr_engine, plate_crop)
        cleaned_text, is_valid = clean_for_voting(raw_text)

        readings = plate_readings.setdefault(track_id, [])
        readings.append(
            {
                "cleaned_text": cleaned_text,
                "ocr_confidence": ocr_conf,
                "frame_number": frame_number,
                "sharpness": sharpness,
                "is_valid": is_valid,
            }
        )

        # Save the sharpest unblurred crop for offline testing
        if sharpness > best_sharpness.get(track_id, -1.0):
            best_sharpness[track_id] = sharpness
            cv2.imwrite(os.path.join(plates_dir, f"{track_id}.jpg"), plate_crop)

        plate_votes[track_id] = vote_plate_readings(
            readings, min_vote_share=config.PLATE_VOTE_MIN_SHARE
        )
    ocr_dt = time.perf_counter() - ocr_t0

    return frame_plate_boxes, plate_detect_dt, ocr_dt, plate_detector_calls, len(eligible)


def get_projected_plate_boxes(tracks, last_rel_plate_boxes):
    """Project recently detected relative plate boxes onto current track boxes."""
    boxes = []
    for track in tracks:
        rel = last_rel_plate_boxes.get(track["track_id"])
        if rel is None:
            continue
        vx1, vy1, vx2, vy2 = track["bbox"]
        vw = max(1, vx2 - vx1)
        vh = max(1, vy2 - vy1)
        boxes.append(
            (
                int(round(vx1 + rel[0] * vw)),
                int(round(vy1 + rel[1] * vh)),
                int(round(vx1 + rel[2] * vw)),
                int(round(vy1 + rel[3] * vh)),
            )
        )
    return boxes


def blur_plate_regions(frame, plate_boxes):
    """Apply Gaussian blur to detected plate regions on the output frame copy."""
    h, w = frame.shape[:2]
    for x1, y1, x2, y2 in plate_boxes:
        bx1 = max(0, min(int(x1), w))
        by1 = max(0, min(int(y1), h))
        bx2 = max(0, min(int(x2), w))
        by2 = max(0, min(int(y2), h))
        if bx2 <= bx1 or by2 <= by1:
            continue

        roi = frame[by1:by2, bx1:bx2]
        kw = max(15, ((bx2 - bx1) // 2) | 1)
        kh = max(15, ((by2 - by1) // 2) | 1)
        frame[by1:by2, bx1:bx2] = cv2.GaussianBlur(roi, (kw, kh), 0)


def scale_boxes(boxes, src_size, dst_size):
    """Scale (x1, y1, x2, y2) boxes from src_size to dst_size."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    sx = dst_w / src_w if src_w > 0 else 1.0
    sy = dst_h / src_h if src_h > 0 else 1.0
    return [
        (
            int(round(x1 * sx)),
            int(round(y1 * sy)),
            int(round(x2 * sx)),
            int(round(y2 * sy)),
        )
        for x1, y1, x2, y2 in boxes
    ]


def scale_tracks(tracks, src_size, dst_size):
    """Scale track bounding boxes and centers from src_size to dst_size for drawing."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    sx = dst_w / src_w if src_w > 0 else 1.0
    sy = dst_h / src_h if src_h > 0 else 1.0
    scaled = []
    for t in tracks:
        x1, y1, x2, y2 = t["bbox"]
        cx, cy = t["center"]
        scaled.append(
            {
                "track_id": t["track_id"],
                "vehicle_type": t["vehicle_type"],
                "bbox": (
                    int(round(x1 * sx)),
                    int(round(y1 * sy)),
                    int(round(x2 * sx)),
                    int(round(y2 * sy)),
                ),
                "center": (cx * sx, cy * sy),
            }
        )
    return scaled


def save_event(
    csv_path,
    track_id,
    vehicle_type,
    direction,
    video_timestamp_seconds,
    speed_kmh=None,
    plate_text="",
    plate_confidence=0.0,
    plate_readings_count=0,
):
    """Append a single vehicle crossing event to the CSV log."""
    speed_value = round(speed_kmh, 1) if speed_kmh is not None else ""
    conf_value = round(plate_confidence, 4) if plate_text else ""
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                track_id,
                vehicle_type,
                direction,
                round(video_timestamp_seconds, 3),
                speed_value,
                plate_text,
                conf_value,
                plate_readings_count,
            ]
        )


def update_event_speed(csv_path, track_id, speed_kmh):
    """Fill in speed_kmh for an already-logged track_id in the CSV file."""
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    updated = False
    target_id = str(track_id)
    for row in rows[1:]:
        if row and row[0] == target_id:
            row[4] = str(round(speed_kmh, 1))
            updated = True

    if updated:
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(rows)


def save_final_plates(csv_path, counted_events, speeds, plate_votes):
    """Write the final voted plate results for all counted vehicles."""
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "track_id",
                "vehicle_type",
                "direction",
                "video_timestamp_seconds",
                "speed_kmh",
                "plate_text",
                "plate_confidence",
                "plate_readings_count",
            ]
        )
        for event in counted_events:
            track_id = event["track_id"]
            speed_kmh = speeds.get(track_id)
            speed_value = round(speed_kmh, 1) if speed_kmh is not None else ""
            plate_text, plate_conf, valid_count = plate_votes.get(
                track_id, ("", 0.0, 0)
            )
            conf_value = round(plate_conf, 4) if plate_text else ""
            writer.writerow(
                [
                    track_id,
                    event["vehicle_type"],
                    event["direction"],
                    round(event["timestamp"], 3),
                    speed_value,
                    plate_text,
                    conf_value,
                    valid_count,
                ]
            )


def format_vehicle_label(
    track_id, vehicle_type, speed_kmh, counted_ids, plate_votes
):
    """Build the on-frame vehicle label showing plate status, type, and speed."""
    voted_plate, _, valid_count = plate_votes.get(track_id, ("", 0.0, 0))
    speed_text = f"{round(speed_kmh)} km/h" if speed_kmh is not None else "-- km/h"

    if valid_count >= config.PLATE_MIN_READINGS and voted_plate:
        plate_part = f"{voted_plate} | {vehicle_type}"
    elif track_id in counted_ids:
        plate_part = f"Plate unclear | {vehicle_type}"
    else:
        plate_part = f"Reading... | {vehicle_type}"

    return f"ID {track_id} {plate_part} {speed_text}"


def draw_overlay(
    frame,
    tracks,
    line_y,
    line_a_y,
    line_b_y,
    counts,
    total_count,
    speeds,
    counted_ids=None,
    plate_votes=None,
):
    """Draw counting/speed lines, tracked bounding boxes, labels, and running totals."""
    frame_height, frame_width = frame.shape[:2]
    counted_ids = counted_ids or set()
    plate_votes = plate_votes or {}

    # Draw both speed lines in a distinct color from the counting line
    cv2.line(frame, (0, line_a_y), (frame_width, line_a_y), config.SPEED_LINE_COLOR, 2)
    cv2.line(frame, (0, line_b_y), (frame_width, line_b_y), config.SPEED_LINE_COLOR, 2)
    cv2.putText(
        frame,
        "LINE A",
        (frame_width - 90, max(20, line_a_y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        config.SPEED_LINE_COLOR,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "LINE B",
        (frame_width - 90, max(20, line_b_y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        config.SPEED_LINE_COLOR,
        2,
        cv2.LINE_AA,
    )

    # Draw horizontal counting line across the frame
    cv2.line(frame, (0, line_y), (frame_width, line_y), (0, 0, 255), 2)

    # Draw each tracked vehicle with plate/speed label and red box when over the speed limit
    for track in tracks:
        track_id = track["track_id"]
        vehicle_type = track["vehicle_type"]
        x1, y1, x2, y2 = track["bbox"]
        cx, cy = map(int, track["center"])

        speed_kmh = speeds.get(track_id)
        is_speeding = speed_kmh is not None and speed_kmh > config.SPEED_LIMIT_KMH
        if is_speeding:
            box_color = (0, 0, 255)
            text_color = (255, 255, 255)
        else:
            box_color = config.CLASS_COLORS.get(vehicle_type, (255, 255, 255))
            text_color = (0, 0, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        cv2.circle(frame, (cx, cy), 4, box_color, -1)

        label = format_vehicle_label(
            track_id, vehicle_type, speed_kmh, counted_ids, plate_votes
        )
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        label_y = max(y1, text_h + baseline + 6)
        cv2.rectangle(
            frame,
            (x1, label_y - text_h - baseline - 4),
            (x1 + text_w + 6, label_y),
            box_color,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (x1 + 3, label_y - baseline - 2),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

    # Draw semi-transparent running totals panel in the top-left corner
    panel_lines = [("Total", total_count, (255, 255, 255))]
    for vehicle_type in config.VEHICLE_CLASSES.values():
        color = config.CLASS_COLORS.get(vehicle_type, (255, 255, 255))
        panel_lines.append((vehicle_type, counts[vehicle_type], color))

    panel_w = 210
    line_h = 26
    panel_h = 16 + len(panel_lines) * line_h
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (12 + panel_w, 12 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    for idx, (name, value, color) in enumerate(panel_lines):
        y_pos = 36 + idx * line_h
        cv2.putText(
            frame,
            f"{name}: {value}",
            (24, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    return frame


def main():
    """Process video: detect/track vehicles, estimate speed, read plates, and save outputs."""
    os.makedirs(os.path.dirname(config.OUTPUT_VIDEO_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(config.OUTPUT_CSV_PATH), exist_ok=True)
    os.makedirs(config.OUTPUT_PLATES_DIR, exist_ok=True)

    with open(config.OUTPUT_CSV_PATH, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "track_id",
                "vehicle_type",
                "direction",
                "video_timestamp_seconds",
                "speed_kmh",
                "plate_text",
                "plate_confidence",
                "plate_readings_count",
            ]
        )

    cap, fps, orig_w, orig_h = load_video(config.VIDEO_PATH)
    detect_w, detect_h = compute_scaled_size(orig_w, orig_h, config.VEHICLE_DETECT_WIDTH)
    out_w, out_h = compute_scaled_size(orig_w, orig_h, config.OUTPUT_VIDEO_WIDTH)

    frame_skip = max(1, config.FRAME_SKIP)
    plate_interval = max(1, config.PLATE_FRAME_INTERVAL)
    output_fps = fps / frame_skip

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(config.OUTPUT_VIDEO_PATH, fourcc, output_fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open output video writer: {config.OUTPUT_VIDEO_PATH}")

    model = YOLO(config.MODEL_PATH)
    plate_model = load_plate_detector(config.PLATE_MODEL_PATH)
    ocr_engine_name, ocr_engine = load_plate_ocr_engine(config.PLATE_OCR_ENGINE)

    # Line positions in original coordinates for counting/speed, and output coordinates for drawing
    orig_line_y = int(orig_h * config.LINE_POSITION)
    orig_line_a_y = int(orig_h * config.LINE_A_POSITION)
    orig_line_b_y = int(orig_h * config.LINE_B_POSITION)
    out_line_y = int(out_h * config.LINE_POSITION)
    out_line_a_y = int(out_h * config.LINE_A_POSITION)
    out_line_b_y = int(out_h * config.LINE_B_POSITION)

    previous_y = {}
    counted_ids = set()
    counted_events = []
    counts = {v_type: 0 for v_type in config.VEHICLE_CLASSES.values()}
    total_count = 0

    speed_previous_y = {}
    line_a_times = {}
    speeds = {}

    plate_readings = {}
    best_sharpness = {}
    plate_votes = {}
    last_rel_plate_boxes = {}

    frame_number = 0
    processed_frames = 0
    total_frame_time_s = 0.0
    vehicle_detect_time_s = 0.0
    plate_detect_time_s = 0.0
    ocr_time_s = 0.0
    total_plate_detector_calls = 0
    total_plate_crops_checked = 0

    try:
        while True:
            ok, orig_frame = cap.read()
            if not ok:
                break
            frame_number += 1

            if (frame_number - 1) % frame_skip != 0:
                continue

            frame_t0 = time.perf_counter()

            # Stage 1: Vehicle detection and tracking on resized copy, scaled back to original size
            veh_t0 = time.perf_counter()
            if (detect_w, detect_h) != (orig_w, orig_h):
                detect_frame = cv2.resize(orig_frame, (detect_w, detect_h))
            else:
                detect_frame = orig_frame
            tracks = detect_and_track(
                model,
                detect_frame,
                config.CONFIDENCE_THRESHOLD,
                config.VEHICLE_CLASSES,
                (orig_w, orig_h),
            )
            vehicle_detect_time_s += time.perf_counter() - veh_t0

            video_timestamp_seconds = frame_number / fps

            # Stage 2 & 3: Plate detection and OCR on full-resolution vehicle crops
            if processed_frames % plate_interval == 0:
                frame_plate_boxes, p_dt, o_dt, p_calls, p_crops = process_vehicle_plates(
                    orig_frame,
                    tracks,
                    plate_model,
                    ocr_engine_name,
                    ocr_engine,
                    frame_number,
                    plate_readings,
                    best_sharpness,
                    plate_votes,
                    last_rel_plate_boxes,
                    config.OUTPUT_PLATES_DIR,
                )
                plate_detect_time_s += p_dt
                ocr_time_s += o_dt
                total_plate_detector_calls += p_calls
                total_plate_crops_checked += p_crops
            else:
                frame_plate_boxes = get_projected_plate_boxes(
                    tracks, last_rel_plate_boxes
                )

            newly_measured = check_speed_crossings(
                tracks,
                orig_line_a_y,
                orig_line_b_y,
                speed_previous_y,
                line_a_times,
                speeds,
                video_timestamp_seconds,
                config.REAL_DISTANCE_METERS,
            )
            for track_id, speed_kmh in newly_measured:
                if track_id in counted_ids:
                    update_event_speed(config.OUTPUT_CSV_PATH, track_id, speed_kmh)

            events = check_line_crossing(
                tracks,
                orig_line_y,
                previous_y,
                counted_ids,
                count_direction=config.COUNT_DIRECTION,
            )
            for track_id, vehicle_type, direction in events:
                counts[vehicle_type] += 1
                total_count += 1
                plate_text, plate_conf, valid_count = plate_votes.get(
                    track_id, ("", 0.0, 0)
                )
                counted_events.append(
                    {
                        "track_id": track_id,
                        "vehicle_type": vehicle_type,
                        "direction": direction,
                        "timestamp": video_timestamp_seconds,
                    }
                )
                save_event(
                    config.OUTPUT_CSV_PATH,
                    track_id,
                    vehicle_type,
                    direction,
                    video_timestamp_seconds,
                    speeds.get(track_id),
                    plate_text,
                    plate_conf,
                    valid_count,
                )

            # Build output video frame at OUTPUT_VIDEO_WIDTH without mutating orig_frame
            if (out_w, out_h) != (orig_w, orig_h):
                out_frame = cv2.resize(orig_frame, (out_w, out_h))
                out_tracks = scale_tracks(tracks, (orig_w, orig_h), (out_w, out_h))
                out_plate_boxes = scale_boxes(
                    frame_plate_boxes, (orig_w, orig_h), (out_w, out_h)
                )
            else:
                out_frame = orig_frame.copy()
                out_tracks = tracks
                out_plate_boxes = frame_plate_boxes

            if config.BLUR_PLATES_IN_OUTPUT and out_plate_boxes:
                blur_plate_regions(out_frame, out_plate_boxes)

            annotated_frame = draw_overlay(
                out_frame,
                out_tracks,
                out_line_y,
                out_line_a_y,
                out_line_b_y,
                counts,
                total_count,
                speeds,
                counted_ids=counted_ids,
                plate_votes=plate_votes,
            )
            writer.write(annotated_frame)
            total_frame_time_s += time.perf_counter() - frame_t0
            processed_frames += 1
            if processed_frames % 100 == 0:
                print(f"Processed {processed_frames} frames...", flush=True)
    finally:
        cap.release()
        writer.release()

    save_final_plates(
        config.OUTPUT_PLATES_FINAL_CSV_PATH, counted_events, speeds, plate_votes
    )

    denom = processed_frames if processed_frames else 1
    avg_frame_ms = (total_frame_time_s / denom) * 1000.0
    avg_veh_ms = (vehicle_detect_time_s / denom) * 1000.0
    avg_plate_ms = (plate_detect_time_s / denom) * 1000.0
    avg_ocr_ms = (ocr_time_s / denom) * 1000.0
    avg_plate_calls = total_plate_detector_calls / denom
    avg_plate_crops = total_plate_crops_checked / denom
    plates_read_count = sum(
        1
        for plate_text, _, valid_count in plate_votes.values()
        if plate_text and valid_count > 0
    )

    print(
        f"Done. Processed {processed_frames} of {frame_number} frames "
        f"(avg {avg_frame_ms:.2f} ms/frame)."
    )
    print(
        f"Stage averages per frame -> vehicle detection: {avg_veh_ms:.2f} ms, "
        f"plate detection: {avg_plate_ms:.2f} ms, OCR: {avg_ocr_ms:.2f} ms."
    )
    print(
        f"Plate detector calls per frame (avg): {avg_plate_calls:.2f} "
        f"(avg {avg_plate_crops:.2f} vehicle crops/frame)."
    )
    print(f"Total vehicles counted: {total_count} ({counts}).")
    print(f"Plates read (tracks with voted plate): {plates_read_count}.")
    print(f"Annotated video saved to: {config.OUTPUT_VIDEO_PATH}")
    print(f"Crossing events saved to: {config.OUTPUT_CSV_PATH}")
    print(f"Final plates saved to: {config.OUTPUT_PLATES_FINAL_CSV_PATH}")
    print(f"Sharpest plate crops saved to: {config.OUTPUT_PLATES_DIR}")


if __name__ == "__main__":
    main()
