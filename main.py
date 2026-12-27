"""Vehicle detection, tracking, speed estimation, and plate reading using YOLOv8."""

import csv
import os
import time
from collections import Counter
import cv2
from ultralytics import YOLO

import config
from plate_detector import crop_plate, detect_plates_batch, load_plate_detector
from plate_reader import load_plate_ocr_engine, read_plate_crop
from plate_utils import check_short_plate_number, clean_for_voting, vote_plate_readings


def compute_scaled_size(orig_width, orig_height, target_width):
    """Compute proportional (width, height) scaled down to target_width if smaller."""
    if target_width and orig_width > target_width:
        scale = target_width / orig_width
        return int(target_width), max(1, int(round(orig_height * scale)))
    return int(orig_width), int(orig_height)


def compute_max_frames(max_seconds, fps):
    """Convert MAX_SECONDS to a frame limit using the video's actual FPS."""
    if max_seconds is None:
        return None
    return max(0, int(round(max_seconds * fps)))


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
    conf_list = (
        boxes.conf.cpu().tolist()
        if getattr(boxes, "conf", None) is not None
        else [1.0] * len(id_list)
    )

    for bbox, cls_id, track_id, conf in zip(xyxy_list, cls_list, id_list, conf_list):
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
                "confidence": float(conf),
                "bbox": (ox1, oy1, ox2, oy2),
                "center": (cx, cy),
            }
        )

    return tracks


def get_highest_confidence_class(conf_totals, read_counts=None, fallback=None):
    """Return the class with highest accumulated confidence (ties keep fallback/first)."""
    if not conf_totals:
        return fallback
    read_counts = read_counts or {}
    return max(
        conf_totals.keys(),
        key=lambda cls_name: (
            conf_totals[cls_name],
            read_counts.get(cls_name, 0),
            cls_name == fallback,
        ),
    )


def update_track_class_stats(
    class_stats, track_id, raw_class, confidence=1.0, min_lead=3
):
    """Accumulate detection confidence per class and stabilize displayed class."""
    state = class_stats.get(track_id)
    if state is None:
        state = {
            "conf_totals": {},
            "read_counts": {},
            "displayed_class": raw_class,
        }
        class_stats[track_id] = state

    conf_totals = state["conf_totals"]
    read_counts = state["read_counts"]
    conf_totals[raw_class] = conf_totals.get(raw_class, 0.0) + float(confidence)
    read_counts[raw_class] = read_counts.get(raw_class, 0) + 1

    best_class = get_highest_confidence_class(
        conf_totals, read_counts, fallback=state["displayed_class"]
    )
    displayed_class = state["displayed_class"]
    if best_class != displayed_class:
        lead = read_counts.get(best_class, 0) - read_counts.get(displayed_class, 0)
        if lead >= min_lead:
            displayed_class = best_class
            state["displayed_class"] = displayed_class

    return displayed_class


def finalize_track_classes(class_stats, counted_events, vehicle_classes):
    """Finalize each track's class by highest total confidence and recompute totals."""
    final_classes = {
        tid: get_highest_confidence_class(
            state["conf_totals"],
            state["read_counts"],
            fallback=state["displayed_class"],
        )
        for tid, state in class_stats.items()
    }
    counts = {v_type: 0 for v_type in vehicle_classes.values()}
    for event in counted_events:
        tid = event["track_id"]
        final_cls = final_classes.get(tid, event["vehicle_type"])
        event["vehicle_type"] = final_cls
        if final_cls in counts:
            counts[final_cls] += 1
    return final_classes, counts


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


def get_speed_kmh(speeds, track_id):
    """Extract numeric speed_kmh from a speed record dict or legacy float."""
    record = speeds.get(track_id)
    if record is None:
        return None
    if isinstance(record, dict):
        return record.get("speed_kmh")
    return float(record)


def get_speed_direction(speeds, track_id):
    """Extract movement direction ('up' or 'down') from a speed record."""
    record = speeds.get(track_id)
    if isinstance(record, dict):
        return record.get("direction", "")
    return ""


def _detect_single_line_crossing(prev_y, curr_y, line_y):
    """Return 'down' or 'up' if movement from prev_y to curr_y crossed line_y."""
    if prev_y < line_y <= curr_y:
        return "down"
    if prev_y > line_y >= curr_y:
        return "up"
    return None


def check_speed_crossings(
    tracks,
    line_a_y,
    line_b_y,
    speed_previous_y,
    first_crossings,
    speeds,
    timestamp_seconds,
    real_distance_meters,
):
    """Measure speed in both directions (A->B or B->A) and record speed with direction."""
    newly_measured = []

    for track in tracks:
        track_id = track["track_id"]
        curr_y = track["center"][1]

        if track_id in speed_previous_y and track_id not in speeds:
            prev_y = speed_previous_y[track_id]
            dir_a = _detect_single_line_crossing(prev_y, curr_y, line_a_y)
            dir_b = _detect_single_line_crossing(prev_y, curr_y, line_b_y)

            crossings_this_frame = []
            if dir_a is not None:
                crossings_this_frame.append(("A", dir_a))
            if dir_b is not None:
                crossings_this_frame.append(("B", dir_b))

            if track_id not in first_crossings:
                # Only record first crossing when a single line is crossed in this frame
                if len(crossings_this_frame) == 1:
                    line_name, direction = crossings_this_frame[0]
                    first_crossings[track_id] = {
                        "line": line_name,
                        "time": timestamp_seconds,
                        "direction": direction,
                    }
            else:
                first = first_crossings[track_id]
                other_line = "B" if first["line"] == "A" else "A"
                for line_name, direction in crossings_this_frame:
                    if line_name != other_line:
                        continue
                    time_diff = timestamp_seconds - first["time"]
                    if time_diff > 0:
                        speed_kmh = (real_distance_meters / time_diff) * 3.6
                        speeds[track_id] = {
                            "speed_kmh": speed_kmh,
                            "direction": direction,
                        }
                        newly_measured.append((track_id, speed_kmh, direction))
                    break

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


def expand_plate_box(bbox, pad_x_frac, pad_y_frac, frame_width, frame_height):
    """Expand bbox by pad_x_frac width and pad_y_frac height per side, clamped to frame."""
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    pad_x = int(round(bw * pad_x_frac))
    pad_y = int(round(bh * pad_y_frac))
    ex1 = max(0, min(int(x1) - pad_x, frame_width))
    ey1 = max(0, min(int(y1) - pad_y, frame_height))
    ex2 = max(0, min(int(x2) + pad_x, frame_width))
    ey2 = max(0, min(int(y2) + pad_y, frame_height))
    return (ex1, ey1, ex2, ey2)


def init_plate_debug_record():
    """Create an empty per-track plate pipeline debug statistics record."""
    return {
        "vehicle_class": "",
        "max_vehicle_width_px": 0,
        "first_frame": None,
        "last_frame": None,
        "frames_seen": 0,
        "frames_vehicle_wide_enough": 0,
        "frames_plate_found": 0,
        "frames_passed_width": 0,
        "frames_passed_sharpness": 0,
        "frames_ocr_ran": 0,
        "frames_ocr_valid": 0,
        "plate_widths": [],
        "plate_sharpnesses": [],
        "top_crops": [],
    }


def record_debug_top_crop(debug_rec, sharpness, frame_number, plate_crop, max_crops=5):
    """Keep up to max_crops sharpest plate crops in memory for a track."""
    debug_rec["top_crops"].append((sharpness, frame_number, plate_crop.copy()))
    debug_rec["top_crops"].sort(key=lambda item: item[0], reverse=True)
    if len(debug_rec["top_crops"]) > max_crops:
        del debug_rec["top_crops"][max_crops:]


def save_plate_debug_report(
    csv_path, debug_dir, plate_debug_stats, counted_ids=None, plate_votes=None
):
    """Write per-track debug CSV and save up to 5 sharpest crops per track."""
    counted_ids = counted_ids or set()
    plate_votes = plate_votes or {}

    parent = os.path.dirname(csv_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    os.makedirs(debug_dir, exist_ok=True)

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "track_id",
                "vehicle_class",
                "max_vehicle_width_px",
                "first_frame",
                "last_frame",
                "counted",
                "final_voted_plate",
                "frames_seen",
                "frames_vehicle_wide_enough",
                "frames_plate_found",
                "frames_passed_width",
                "frames_passed_sharpness",
                "frames_ocr_ran",
                "frames_ocr_valid",
                "plate_widths",
                "plate_sharpnesses",
            ]
        )

        for track_id in sorted(plate_debug_stats):
            rec = plate_debug_stats[track_id]
            widths_str = ";".join(str(w) for w in rec["plate_widths"])
            sharp_str = ";".join(f"{s:.2f}" for s in rec["plate_sharpnesses"])
            is_counted = "true" if track_id in counted_ids else "false"
            final_voted_plate = plate_votes.get(track_id, ("", 0.0, 0))[0]
            writer.writerow(
                [
                    track_id,
                    rec["vehicle_class"],
                    rec["max_vehicle_width_px"],
                    rec["first_frame"] if rec["first_frame"] is not None else "",
                    rec["last_frame"] if rec["last_frame"] is not None else "",
                    is_counted,
                    final_voted_plate,
                    rec["frames_seen"],
                    rec["frames_vehicle_wide_enough"],
                    rec["frames_plate_found"],
                    rec["frames_passed_width"],
                    rec["frames_passed_sharpness"],
                    rec["frames_ocr_ran"],
                    rec["frames_ocr_valid"],
                    widths_str,
                    sharp_str,
                ]
            )

            if rec["top_crops"]:
                track_dir = os.path.join(debug_dir, str(track_id))
                os.makedirs(track_dir, exist_ok=True)
                for old_name in os.listdir(track_dir):
                    if old_name.lower().endswith(".jpg"):
                        os.remove(os.path.join(track_dir, old_name))
                for rank, (sharp, f_num, crop_img) in enumerate(
                    rec["top_crops"], start=1
                ):
                    filename = f"rank{rank}_f{f_num:05d}_s{sharp:.1f}.jpg"
                    cv2.imwrite(os.path.join(track_dir, filename), crop_img)


def print_plate_debug_summary(plate_debug_stats, csv_path, debug_dir):
    """Print how many tracks reached each stage of the plate reading pipeline."""
    total_tracks = len(plate_debug_stats)
    stages = [
        ("Frames seen", "frames_seen"),
        (
            f"Vehicle wide enough (>= {config.PLATE_MIN_VEHICLE_WIDTH_PX} px)",
            "frames_vehicle_wide_enough",
        ),
        ("Plate detector found plate", "frames_plate_found"),
        (
            f"Passed plate width gate (>= {config.PLATE_MIN_WIDTH_PX} px)",
            "frames_passed_width",
        ),
        (
            f"Passed sharpness gate (>= {config.PLATE_MIN_SHARPNESS})",
            "frames_passed_sharpness",
        ),
        ("OCR ran", "frames_ocr_ran"),
        ("OCR returned valid plate", "frames_ocr_valid"),
    ]
    print("=== Plate Reading Debug Summary ===")
    print(f"Total tracks seen: {total_tracks}")
    for label, key in stages:
        reached = sum(1 for rec in plate_debug_stats.values() if rec[key] > 0)
        print(f"  {label}: {reached}/{total_tracks}")

    near_tracks = [
        rec for rec in plate_debug_stats.values() if rec["max_vehicle_width_px"] >= 400
    ]
    near_total = len(near_tracks)
    near_found = sum(1 for rec in near_tracks if rec["frames_plate_found"] > 0)
    near_valid = sum(1 for rec in near_tracks if rec["frames_ocr_valid"] > 0)
    print(
        f"Near-camera vehicles (max_vehicle_width_px >= 400): {near_total} total | "
        f"plate found: {near_found}/{near_total} | valid plate: {near_valid}/{near_total}"
    )
    print(f"Plate debug CSV saved to: {csv_path}")
    print(f"Plate debug crops saved to: {debug_dir}")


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
    plate_debug_stats=None,
    short_numbers=None,
):
    """Detect plates in lower 60% of eligible full-res vehicle crops and update votes."""
    plate_detect_t0 = time.perf_counter()
    orig_h, orig_w = orig_frame.shape[:2]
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

        if plate_debug_stats is not None:
            debug_rec = plate_debug_stats.setdefault(
                track_id, init_plate_debug_record()
            )
            debug_rec["frames_vehicle_wide_enough"] += 1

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
            passed_width = crop_width >= config.PLATE_MIN_WIDTH_PX
            passed_sharpness = sharpness >= config.PLATE_MIN_SHARPNESS

            if plate_debug_stats is not None:
                debug_rec = plate_debug_stats.setdefault(
                    track_id, init_plate_debug_record()
                )
                debug_rec["frames_plate_found"] += 1
                debug_rec["plate_widths"].append(crop_width)
                debug_rec["plate_sharpnesses"].append(sharpness)
                if passed_width:
                    debug_rec["frames_passed_width"] += 1
                if passed_sharpness:
                    debug_rec["frames_passed_sharpness"] += 1
                record_debug_top_crop(
                    debug_rec,
                    sharpness,
                    frame_number,
                    plate_crop,
                    max_crops=config.PLATE_DEBUG_TOP_CROPS,
                )

            if not (passed_width and passed_sharpness):
                continue

            # Expand plate box in original full-res frame before running OCR
            expanded_box = expand_plate_box(
                global_box,
                config.PLATE_CROP_PAD_X,
                config.PLATE_CROP_PAD_Y,
                orig_w,
                orig_h,
            )
            padded_plate_crop = crop_plate(orig_frame, expanded_box)
            if padded_plate_crop is None:
                continue

            ocr_candidates.append((track_id, padded_plate_crop, sharpness))

    plate_detect_dt = time.perf_counter() - plate_detect_t0

    ocr_t0 = time.perf_counter()
    for track_id, plate_crop, sharpness in ocr_candidates:
        raw_text, ocr_conf = read_plate_crop(ocr_engine_name, ocr_engine, plate_crop)
        cleaned_text, is_valid = clean_for_voting(raw_text)

        if plate_debug_stats is not None:
            debug_rec = plate_debug_stats.setdefault(
                track_id, init_plate_debug_record()
            )
            debug_rec["frames_ocr_ran"] += 1
            if is_valid:
                debug_rec["frames_ocr_valid"] += 1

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

        raw_voted, avg_share, valid_count = vote_plate_readings(
            readings, min_vote_share=config.PLATE_VOTE_MIN_SHARE
        )
        marked_plate, is_short = check_short_plate_number(raw_voted)
        plate_votes[track_id] = (marked_plate, avg_share, valid_count)
        if short_numbers is not None:
            short_numbers[track_id] = is_short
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
        item = {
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
        if "confidence" in t:
            item["confidence"] = t["confidence"]
        scaled.append(item)
    return scaled


def save_event(
    csv_path,
    track_id,
    vehicle_type,
    direction,
    video_timestamp_seconds,
    speed_kmh=None,
    speed_direction="",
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
                speed_direction,
                plate_text,
                conf_value,
                plate_readings_count,
            ]
        )


def update_event_speed(csv_path, track_id, speed_kmh, speed_direction=""):
    """Fill in speed_kmh and speed_direction for an already-logged track_id."""
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    updated = False
    target_id = str(track_id)
    for row in rows[1:]:
        if row and row[0] == target_id:
            row[4] = str(round(speed_kmh, 1))
            if len(row) > 5:
                row[5] = speed_direction
            updated = True

    if updated:
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(rows)


def update_event_vehicle_types(csv_path, final_classes):
    """Update vehicle_type in events.csv with each counted track's final class."""
    if not final_classes or not os.path.exists(csv_path):
        return
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    updated = False
    for row in rows[1:]:
        if not row:
            continue
        try:
            tid = int(row[0])
        except ValueError:
            continue
        final_cls = final_classes.get(tid)
        if final_cls and len(row) > 1 and row[1] != final_cls:
            row[1] = final_cls
            updated = True

    if updated:
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(rows)


def plate_distance_ignoring_q(plate_a, plate_b):
    """Edit distance between two voted plates where '?' matches any character at cost 0."""
    len_a, len_b = len(plate_a), len(plate_b)
    prev = list(range(len_b + 1))
    for i, ca in enumerate(plate_a, start=1):
        curr = [i]
        for j, cb in enumerate(plate_b, start=1):
            sub_cost = 0 if (ca == cb or ca == "?" or cb == "?") else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + sub_cost))
        prev = curr
    return prev[-1]


def plates_match_for_merge(plate_a, plate_b):
    """Return True if two non-empty plates match or differ by at most 1 char ignoring '?'."""
    if not plate_a or not plate_b:
        return False
    if sum(c != "?" for c in plate_a) < 4 or sum(c != "?" for c in plate_b) < 4:
        return False
    return plate_distance_ignoring_q(plate_a, plate_b) <= 1


def frames_overlap_or_close(first_a, last_a, first_b, last_b, max_gap_frames):
    """Return True if [first_a, last_a] and [first_b, last_b] overlap or are within max_gap."""
    gap = max(first_a, first_b) - min(last_a, last_b)
    return gap <= max_gap_frames


def merge_vehicle_tracks(
    track_metadata, plate_votes, plate_readings, counted_ids, max_gap_frames=60
):
    """Merge tracks with matching plates and close/overlapping frame ranges."""
    track_ids = sorted(track_metadata.keys())
    parent = {tid: tid for tid in track_ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for idx, t1 in enumerate(track_ids):
        plate1 = plate_votes.get(t1, ("", 0.0, 0))[0]
        if not plate1:
            continue
        meta1 = track_metadata[t1]
        for t2 in track_ids[idx + 1 :]:
            plate2 = plate_votes.get(t2, ("", 0.0, 0))[0]
            if not plate2:
                continue
            meta2 = track_metadata[t2]
            if plates_match_for_merge(plate1, plate2) and frames_overlap_or_close(
                meta1["first_frame"],
                meta1["last_frame"],
                meta2["first_frame"],
                meta2["last_frame"],
                max_gap_frames,
            ):
                union(t1, t2)

    groups = {}
    for tid in track_ids:
        groups.setdefault(find(tid), []).append(tid)

    merged_vehicles = []
    for group_ids in groups.values():
        combined_classes = Counter()
        for tid in group_ids:
            combined_classes.update(track_metadata[tid]["classes"])

        most_common_class = (
            combined_classes.most_common(1)[0][0] if combined_classes else ""
        )
        classes_seen = ";".join(cls for cls, _ in combined_classes.most_common())
        first_frame = min(track_metadata[tid]["first_frame"] for tid in group_ids)
        last_frame = max(track_metadata[tid]["last_frame"] for tid in group_ids)
        is_counted = any(tid in counted_ids for tid in group_ids)

        combined_readings = [
            r for tid in group_ids for r in plate_readings.get(tid, [])
        ]
        raw_voted, vote_share, valid_count = vote_plate_readings(
            combined_readings, min_vote_share=config.PLATE_VOTE_MIN_SHARE
        )
        revoted_plate, is_short = check_short_plate_number(raw_voted)

        merged_vehicles.append(
            {
                "track_ids": group_ids,
                "vehicle_class": most_common_class,
                "vehicle_classes_seen": classes_seen,
                "first_frame": first_frame,
                "last_frame": last_frame,
                "counted": is_counted,
                "voted_plate": revoted_plate,
                "plate_confidence": vote_share,
                "plate_readings_count": valid_count,
                "short_number": is_short,
            }
        )

    merged_vehicles.sort(key=lambda item: (item["first_frame"], item["track_ids"][0]))
    return merged_vehicles


def save_merged_vehicles_csv(csv_path, merged_vehicles):
    """Write merged post-processed vehicle records to CSV."""
    parent = os.path.dirname(csv_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "merged_track_ids",
                "vehicle_class",
                "vehicle_classes_seen",
                "first_frame",
                "last_frame",
                "counted",
                "voted_plate",
                "plate_confidence",
                "plate_readings_count",
                "short_number",
            ]
        )
        for item in merged_vehicles:
            plate_text = item["voted_plate"]
            conf_value = round(item["plate_confidence"], 4) if plate_text else ""
            writer.writerow(
                [
                    ";".join(str(tid) for tid in item["track_ids"]),
                    item["vehicle_class"],
                    item["vehicle_classes_seen"],
                    item["first_frame"],
                    item["last_frame"],
                    "true" if item["counted"] else "false",
                    plate_text,
                    conf_value,
                    item["plate_readings_count"],
                    "true" if item["short_number"] else "false",
                ]
            )


def save_final_plates(
    csv_path, counted_events, speeds, plate_votes, short_numbers=None
):
    """Write the final voted plate and speed results for all counted vehicles."""
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "track_id",
                "vehicle_type",
                "direction",
                "video_timestamp_seconds",
                "speed_kmh",
                "speed_direction",
                "plate_text",
                "plate_confidence",
                "plate_readings_count",
                "short_number",
            ]
        )
        for event in counted_events:
            track_id = event["track_id"]
            speed_kmh = get_speed_kmh(speeds, track_id)
            speed_dir = get_speed_direction(speeds, track_id)
            speed_value = round(speed_kmh, 1) if speed_kmh is not None else ""
            plate_text, plate_conf, valid_count = plate_votes.get(
                track_id, ("", 0.0, 0)
            )
            if short_numbers is not None and track_id in short_numbers:
                is_short = bool(short_numbers[track_id])
            else:
                _, is_short = check_short_plate_number(plate_text)
            conf_value = round(plate_conf, 4) if plate_text else ""
            writer.writerow(
                [
                    track_id,
                    event["vehicle_type"],
                    event["direction"],
                    round(event["timestamp"], 3),
                    speed_value,
                    speed_dir,
                    plate_text,
                    conf_value,
                    valid_count,
                    "true" if is_short else "false",
                ]
            )


def format_vehicle_label(
    track_id,
    vehicle_type,
    speed_kmh,
    counted_ids,
    plate_votes,
    speed_enabled=True,
):
    """Build the on-frame vehicle label showing plate status, type, and optional speed."""
    voted_plate, _, valid_count = plate_votes.get(track_id, ("", 0.0, 0))

    if valid_count >= config.PLATE_MIN_READINGS and voted_plate:
        plate_part = f"{voted_plate} | {vehicle_type}"
    elif track_id in counted_ids:
        plate_part = f"Plate unclear | {vehicle_type}"
    else:
        plate_part = f"Reading... | {vehicle_type}"

    if not speed_enabled:
        return f"ID {track_id} {plate_part}"

    speed_text = f"{round(speed_kmh)} km/h" if speed_kmh is not None else "-- km/h"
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
    speed_enabled=True,
):
    """Draw counting/speed lines, tracked bounding boxes, labels, and running totals."""
    frame_height, frame_width = frame.shape[:2]
    counted_ids = counted_ids or set()
    plate_votes = plate_votes or {}

    # Draw both speed lines only when speed estimation is enabled
    if speed_enabled:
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

        speed_kmh = get_speed_kmh(speeds, track_id) if speed_enabled else None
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
            track_id,
            vehicle_type,
            speed_kmh,
            counted_ids,
            plate_votes,
            speed_enabled=speed_enabled,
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
    output_video_path = config.get_output_path(config.OUTPUT_VIDEO_PATH)
    output_csv_path = config.get_output_path(config.OUTPUT_CSV_PATH)
    output_plates_dir = config.get_output_path(config.OUTPUT_PLATES_DIR)
    output_plates_final_path = config.get_output_path(config.OUTPUT_PLATES_FINAL_CSV_PATH)

    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    os.makedirs(output_plates_dir, exist_ok=True)

    with open(output_csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "track_id",
                "vehicle_type",
                "direction",
                "video_timestamp_seconds",
                "speed_kmh",
                "speed_direction",
                "plate_text",
                "plate_confidence",
                "plate_readings_count",
            ]
        )

    cap, fps, orig_w, orig_h = load_video(config.VIDEO_PATH)
    detect_w, detect_h = compute_scaled_size(orig_w, orig_h, config.VEHICLE_DETECT_WIDTH)
    out_w, out_h = compute_scaled_size(orig_w, orig_h, config.OUTPUT_VIDEO_WIDTH)
    max_frames = compute_max_frames(config.MAX_SECONDS, fps)

    frame_skip = max(1, config.FRAME_SKIP)
    plate_interval = max(1, config.PLATE_FRAME_INTERVAL)
    output_fps = fps / frame_skip

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, output_fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open output video writer: {output_video_path}")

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
    counted_event_by_id = {}
    counts = {v_type: 0 for v_type in config.VEHICLE_CLASSES.values()}
    total_count = 0
    class_stats = {}

    speed_previous_y = {}
    first_speed_crossings = {}
    speeds = {}

    plate_readings = {}
    best_sharpness = {}
    plate_votes = {}
    short_numbers = {}
    last_rel_plate_boxes = {}
    track_metadata = {}
    plate_debug_stats = {} if config.PLATE_DEBUG else None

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
            if max_frames is not None and frame_number >= max_frames:
                break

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

            for track in tracks:
                tid = track["track_id"]
                raw_vehicle_type = track["vehicle_type"]
                raw_confidence = track.get("confidence", 1.0)
                stabilized_class = update_track_class_stats(
                    class_stats,
                    tid,
                    raw_vehicle_type,
                    confidence=raw_confidence,
                    min_lead=config.VEHICLE_CLASS_SWITCH_MIN_LEAD,
                )
                track["vehicle_type"] = stabilized_class

                if tid in counted_event_by_id:
                    prev_counted_class = counted_event_by_id[tid]["vehicle_type"]
                    if prev_counted_class != stabilized_class:
                        counts[prev_counted_class] = max(
                            0, counts.get(prev_counted_class, 0) - 1
                        )
                        counts[stabilized_class] = counts.get(stabilized_class, 0) + 1
                        counted_event_by_id[tid]["vehicle_type"] = stabilized_class

                meta = track_metadata.setdefault(
                    tid,
                    {"classes": Counter(), "first_frame": frame_number, "last_frame": frame_number},
                )
                meta["classes"][raw_vehicle_type] += 1
                meta["last_frame"] = frame_number

                if plate_debug_stats is not None:
                    debug_rec = plate_debug_stats.setdefault(
                        tid, init_plate_debug_record()
                    )
                    vx1, _, vx2, _ = track["bbox"]
                    veh_width = vx2 - vx1
                    debug_rec["vehicle_class"] = track["vehicle_type"]
                    if veh_width > debug_rec["max_vehicle_width_px"]:
                        debug_rec["max_vehicle_width_px"] = veh_width
                    if debug_rec["first_frame"] is None:
                        debug_rec["first_frame"] = frame_number
                    debug_rec["last_frame"] = frame_number
                    debug_rec["frames_seen"] += 1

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
                    output_plates_dir,
                    plate_debug_stats=plate_debug_stats,
                    short_numbers=short_numbers,
                )
                plate_detect_time_s += p_dt
                ocr_time_s += o_dt
                total_plate_detector_calls += p_calls
                total_plate_crops_checked += p_crops
            else:
                frame_plate_boxes = get_projected_plate_boxes(
                    tracks, last_rel_plate_boxes
                )

            if config.SPEED_ENABLED:
                newly_measured = check_speed_crossings(
                    tracks,
                    orig_line_a_y,
                    orig_line_b_y,
                    speed_previous_y,
                    first_speed_crossings,
                    speeds,
                    video_timestamp_seconds,
                    config.REAL_DISTANCE_METERS,
                )
                for track_id, speed_kmh, speed_dir in newly_measured:
                    if track_id in counted_ids:
                        update_event_speed(
                            output_csv_path, track_id, speed_kmh, speed_dir
                        )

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
                event = {
                    "track_id": track_id,
                    "vehicle_type": vehicle_type,
                    "direction": direction,
                    "timestamp": video_timestamp_seconds,
                }
                counted_events.append(event)
                counted_event_by_id[track_id] = event
                save_event(
                    output_csv_path,
                    track_id,
                    vehicle_type,
                    direction,
                    video_timestamp_seconds,
                    get_speed_kmh(speeds, track_id),
                    get_speed_direction(speeds, track_id),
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
                speed_enabled=config.SPEED_ENABLED,
            )
            writer.write(annotated_frame)
            total_frame_time_s += time.perf_counter() - frame_t0
            processed_frames += 1
            if processed_frames % 100 == 0:
                print(f"Processed {processed_frames} frames...", flush=True)
    finally:
        cap.release()
        writer.release()

    final_classes, counts = finalize_track_classes(
        class_stats, counted_events, config.VEHICLE_CLASSES
    )
    update_event_vehicle_types(output_csv_path, final_classes)
    if plate_debug_stats is not None:
        for tid, debug_rec in plate_debug_stats.items():
            if tid in final_classes:
                debug_rec["vehicle_class"] = final_classes[tid]

    save_final_plates(
        output_plates_final_path,
        counted_events,
        speeds,
        plate_votes,
        short_numbers=short_numbers,
    )

    merged_vehicles_path = config.get_output_path(config.OUTPUT_VEHICLES_MERGED_CSV_PATH)
    merged_vehicles = merge_vehicle_tracks(
        track_metadata,
        plate_votes,
        plate_readings,
        counted_ids,
        max_gap_frames=config.PLATE_MERGE_MAX_GAP_FRAMES,
    )
    save_merged_vehicles_csv(merged_vehicles_path, merged_vehicles)
    merged_groups_count = sum(1 for item in merged_vehicles if len(item["track_ids"]) > 1)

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
    print(f"Annotated video saved to: {output_video_path}")
    print(f"Crossing events saved to: {output_csv_path}")
    print(f"Final plates saved to: {output_plates_final_path}")
    print(f"Sharpest plate crops saved to: {output_plates_dir}")
    print(
        f"Merged vehicles ({len(track_metadata)} tracks -> {len(merged_vehicles)} vehicles, "
        f"{merged_groups_count} merged groups) saved to: {merged_vehicles_path}"
    )

    if plate_debug_stats is not None:
        debug_csv_path = config.get_output_path(config.PLATE_DEBUG_CSV_PATH)
        debug_dir = config.get_output_path(config.PLATE_DEBUG_DIR)
        save_plate_debug_report(
            debug_csv_path,
            debug_dir,
            plate_debug_stats,
            counted_ids=counted_ids,
            plate_votes=plate_votes,
        )
        print_plate_debug_summary(plate_debug_stats, debug_csv_path, debug_dir)


if __name__ == "__main__":
    main()
