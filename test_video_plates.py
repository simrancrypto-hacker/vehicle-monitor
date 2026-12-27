"""Unit tests for video plate quality gating, voting, labels, and final CSV output."""

import csv
import os
import tempfile
import unittest

import cv2
import numpy as np

import main
import plate_utils


class TestVideoPlates(unittest.TestCase):
    """Verify voting, label formatting, quality checks, and CSV output."""

    def test_voting_length_tiebreak_and_uncertainty(self):
        """Most common length wins; character below 50% share becomes '?'."""
        readings = [
            {"cleaned_text": "HR26DK8009", "ocr_confidence": 0.9, "is_valid": True},
            {"cleaned_text": "HR26DK8009", "ocr_confidence": 0.8, "is_valid": True},
            {"cleaned_text": "HR26DJ8009", "ocr_confidence": 0.4, "is_valid": True},
            {"cleaned_text": "INVALID", "ocr_confidence": 0.99, "is_valid": False},
        ]
        plate, share, valid_count = plate_utils.vote_plate_readings(
            readings, min_vote_share=0.5
        )
        self.assertEqual(plate, "HR26DK8009")
        self.assertEqual(valid_count, 3)
        self.assertGreater(share, 0.9)

        uncertain_readings = [
            {"cleaned_text": "HR26DK8009", "ocr_confidence": 0.4, "is_valid": True},
            {"cleaned_text": "HR26DJ8009", "ocr_confidence": 0.4, "is_valid": True},
            {"cleaned_text": "HR26DL8009", "ocr_confidence": 0.4, "is_valid": True},
        ]
        plate2, _, valid_count2 = plate_utils.vote_plate_readings(
            uncertain_readings, min_vote_share=0.5
        )
        self.assertEqual(plate2, "HR26D?8009")
        self.assertEqual(valid_count2, 3)

    def test_vehicle_label_states(self):
        """Verify Reading..., voted plate | vehicle_type, and Plate unclear labels."""
        # Fewer than 3 valid readings and not counted -> Reading...
        label_reading = main.format_vehicle_label(
            12, "car", None, set(), {12: ("HR26DK8009", 0.9, 2)}
        )
        self.assertEqual(label_reading, "ID 12 Reading... | car -- km/h")

        # 3+ valid readings -> voted plate | vehicle_type
        label_voted = main.format_vehicle_label(
            12, "car", 38.0, {12}, {12: ("HR26DK8009", 0.95, 3)}
        )
        self.assertEqual(label_voted, "ID 12 HR26DK8009 | car 38 km/h")

        # Counted with fewer than 3 valid readings -> Plate unclear
        label_unclear = main.format_vehicle_label(
            12, "car", 38.0, {12}, {12: ("HR26DK8009", 0.9, 1)}
        )
        self.assertEqual(label_unclear, "ID 12 Plate unclear | car 38 km/h")

    def test_sharpness_and_final_plates_csv(self):
        """Sharp image scores higher than blurred image and save_final_plates writes final votes."""
        sharp = np.zeros((40, 120, 3), dtype=np.uint8)
        cv2.putText(sharp, "HR26DK8009", (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        blurry = cv2.GaussianBlur(sharp, (15, 15), 5)
        self.assertGreater(main.compute_sharpness(sharp), main.compute_sharpness(blurry))

        with tempfile.TemporaryDirectory() as tmp:
            final_csv = os.path.join(tmp, "plates_final.csv")
            counted_events = [
                {
                    "track_id": 7,
                    "vehicle_type": "car",
                    "direction": "down",
                    "timestamp": 1.25,
                }
            ]
            speeds = {7: {"speed_kmh": 42.3, "direction": "down"}}
            plate_votes = {7: ("HR26DK8009", 0.96, 4)}
            main.save_final_plates(final_csv, counted_events, speeds, plate_votes)

            with open(final_csv, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(
                rows[0],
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
                ],
            )
            self.assertEqual(
                rows[1],
                [
                    "7",
                    "car",
                    "down",
                    "1.25",
                    "42.3",
                    "down",
                    "HR26DK8009",
                    "0.96",
                    "4",
                    "false",
                ],
            )

    def test_scaled_sizes_count_direction_and_plate_blur(self):
        """Verify 4K scaling, COUNT_DIRECTION filtering, and non-destructive plate blur."""
        self.assertEqual(main.compute_scaled_size(3840, 2160, 1280), (1280, 720))
        self.assertEqual(main.compute_scaled_size(3840, 2160, 1920), (1920, 1080))
        self.assertEqual(main.compute_scaled_size(1280, 720, 1920), (1280, 720))

        # Test COUNT_DIRECTION = "up" vs "down" vs "both"
        tracks_frame1 = [
            {"track_id": 1, "vehicle_type": "car", "bbox": (0, 0, 10, 10), "center": (5, 120)},
            {"track_id": 2, "vehicle_type": "car", "bbox": (0, 0, 10, 10), "center": (5, 80)},
        ]
        tracks_frame2 = [
            {"track_id": 1, "vehicle_type": "car", "bbox": (0, 0, 10, 10), "center": (5, 80)},   # moved up across 100
            {"track_id": 2, "vehicle_type": "car", "bbox": (0, 0, 10, 10), "center": (5, 120)},  # moved down across 100
        ]

        prev_up = {}
        counted_up = set()
        main.check_line_crossing(tracks_frame1, 100, prev_up, counted_up, "up")
        ev_up = main.check_line_crossing(tracks_frame2, 100, prev_up, counted_up, "up")
        self.assertEqual(ev_up, [(1, "car", "up")])

        prev_down = {}
        counted_down = set()
        main.check_line_crossing(tracks_frame1, 100, prev_down, counted_down, "down")
        ev_down = main.check_line_crossing(tracks_frame2, 100, prev_down, counted_down, "down")
        self.assertEqual(ev_down, [(2, "car", "down")])

        # Test plate blurring does not alter orig_frame
        orig = np.zeros((200, 300, 3), dtype=np.uint8)
        cv2.putText(orig, "MH12AB", (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
        out = orig.copy()
        main.blur_plate_regions(out, [(50, 80, 180, 125)])
        self.assertFalse(np.array_equal(orig, out))
        self.assertGreater(main.compute_sharpness(orig), main.compute_sharpness(out))

    def test_plate_detection_cost_reductions(self):
        """Verify min vehicle width filter, lower-60% crop, batching, and confident stop."""
        orig = np.zeros((400, 600, 3), dtype=np.uint8)
        crop, y_off = main.crop_lower_vehicle_region(orig, (100, 100, 300, 300), 0.60)
        self.assertEqual(crop.shape, (120, 200, 3))
        self.assertEqual(y_off, 180)

        votes = {
            1: ("HR26DK8009", 0.90, 5),  # confident -> skip detector/OCR
            2: ("HR26DK8009", 0.90, 4),  # < 5 readings -> run detector
            3: ("HR26DK8009", 0.70, 5),  # < 0.8 share -> run detector
        }
        self.assertTrue(main.is_track_confident(1, votes))
        self.assertFalse(main.is_track_confident(2, votes))
        self.assertFalse(main.is_track_confident(3, votes))

        tracks = [
            {"track_id": 1, "vehicle_type": "car", "bbox": (10, 100, 210, 300), "center": (110, 200)},
            {"track_id": 2, "vehicle_type": "car", "bbox": (220, 100, 420, 300), "center": (320, 200)},
            {"track_id": 4, "vehicle_type": "car", "bbox": (450, 100, 540, 200), "center": (495, 150)},  # width 90 < 150
        ]
        last_rel = {1: (0.2, 0.7, 0.8, 0.9)}
        captured = {}
        orig_batch = main.detect_plates_batch

        def mock_batch(model, images, conf_threshold=0.25, imgsz=320):
            captured["count"] = len(images)
            captured["imgsz"] = imgsz
            return [[] for _ in images]

        main.detect_plates_batch = mock_batch
        try:
            with tempfile.TemporaryDirectory() as tmp:
                boxes, _, _, calls, crops_checked = main.process_vehicle_plates(
                    orig, tracks, None, "fast-plate-ocr", None, 1, {}, {}, votes, last_rel, tmp
                )
        finally:
            main.detect_plates_batch = orig_batch

        # Only track 2 ran (track 1 stopped early, track 4 was narrower than 150 px)
        self.assertEqual(captured["count"], 1)
        self.assertEqual(captured["imgsz"], main.config.PLATE_DETECT_IMGSZ)
        self.assertEqual(calls, 1)
        self.assertEqual(crops_checked, 1)
        # Confident track 1 still kept its projected blur box
        self.assertEqual(len(boxes), 1)

    def test_max_seconds_and_output_prefix(self):
        """Verify MAX_SECONDS frame limit calculation and OUTPUT_PREFIX path naming."""
        self.assertIsNone(main.compute_max_frames(None, 30.0))
        self.assertEqual(main.compute_max_frames(10, 30.0), 300)
        self.assertEqual(main.compute_max_frames(2.5, 23.976), 60)
        self.assertEqual(main.compute_max_frames(0, 30.0), 0)

        # Empty prefix leaves paths unchanged
        self.assertEqual(main.config.get_output_path("output/annotated.mp4", ""), "output/annotated.mp4")

        # Prefix without and with trailing underscore applies cleanly and is idempotent
        for prefix in ("4k_test", "4k_test_"):
            self.assertEqual(
                main.config.get_output_path("output/annotated.mp4", prefix),
                os.path.join("output", "4k_test_annotated.mp4"),
            )
            self.assertEqual(
                main.config.get_output_path("output/events.csv", prefix),
                os.path.join("output", "4k_test_events.csv"),
            )
            self.assertEqual(
                main.config.get_output_path("output/plate_results.csv", prefix),
                os.path.join("output", "4k_test_plate_results.csv"),
            )
            self.assertEqual(
                main.config.get_output_path("output/plates_final.csv", prefix),
                os.path.join("output", "4k_test_plates_final.csv"),
            )
            self.assertEqual(
                main.config.get_output_path("output/accuracy_report.txt", prefix),
                os.path.join("output", "4k_test_accuracy_report.txt"),
            )
            already = os.path.join("output", "4k_test_events.csv")
            self.assertEqual(main.config.get_output_path(already, prefix), already)

    def test_bidirectional_speed_estimation_and_flag(self):
        """Verify speed estimation in both A->B (down) and B->A (up) directions."""
        prev_y = {}
        first_crossings = {}
        speeds = {}
        line_a_y, line_b_y = 200, 400

        # Track 1 moves down (A -> B over 0.5s => 72 km/h); Track 2 moves up (B -> A over 1.0s => 36 km/h)
        main.check_speed_crossings(
            [
                {"track_id": 1, "center": (50, 180)},
                {"track_id": 2, "center": (150, 420)},
            ],
            line_a_y,
            line_b_y,
            prev_y,
            first_crossings,
            speeds,
            1.0,
            10,
        )
        main.check_speed_crossings(
            [
                {"track_id": 1, "center": (50, 210)},  # crosses A down at t=1.5
                {"track_id": 2, "center": (150, 390)}, # crosses B up at t=1.5
            ],
            line_a_y,
            line_b_y,
            prev_y,
            first_crossings,
            speeds,
            1.5,
            10,
        )
        res_down = main.check_speed_crossings(
            [
                {"track_id": 1, "center": (50, 410)},  # crosses B down at t=2.0 (dt=0.5s)
                {"track_id": 2, "center": (150, 300)},
            ],
            line_a_y,
            line_b_y,
            prev_y,
            first_crossings,
            speeds,
            2.0,
            10,
        )
        res_up = main.check_speed_crossings(
            [
                {"track_id": 1, "center": (50, 450)},
                {"track_id": 2, "center": (150, 190)}, # crosses A up at t=2.5 (dt=1.0s)
            ],
            line_a_y,
            line_b_y,
            prev_y,
            first_crossings,
            speeds,
            2.5,
            10,
        )

        self.assertEqual(len(res_down), 1)
        self.assertEqual(res_down[0][0], 1)
        self.assertAlmostEqual(res_down[0][1], 72.0)
        self.assertEqual(res_down[0][2], "down")
        self.assertEqual(speeds[1]["direction"], "down")

        self.assertEqual(len(res_up), 1)
        self.assertEqual(res_up[0][0], 2)
        self.assertAlmostEqual(res_up[0][1], 36.0)
        self.assertEqual(res_up[0][2], "up")
        self.assertEqual(speeds[2]["direction"], "up")

        # SPEED_ENABLED=False hides speed text on labels
        label_no_speed = main.format_vehicle_label(
            2, "car", 36.0, {2}, {}, speed_enabled=False
        )
        self.assertNotIn("km/h", label_no_speed)

    def test_plate_debug_report_and_top5_crops(self):
        """Verify extended debug columns, widths/sharpness storage, and top-5 crops."""
        stats = {}
        rec = stats.setdefault(10, main.init_plate_debug_record())
        rec["vehicle_class"] = "car"
        rec["max_vehicle_width_px"] = 450
        rec["first_frame"] = 1
        rec["last_frame"] = 15
        rec["frames_seen"] = 8
        rec["frames_vehicle_wide_enough"] = 7
        rec["frames_plate_found"] = 6
        rec["frames_passed_width"] = 5
        rec["frames_passed_sharpness"] = 4
        rec["frames_ocr_ran"] = 4
        rec["frames_ocr_valid"] = 3
        rec["plate_widths"] = [72, 85, 90, 95, 100, 104]
        rec["plate_sharpnesses"] = [20.0, 55.0, 80.0, 95.0, 110.0, 130.0]

        for idx, sharp in enumerate(rec["plate_sharpnesses"], start=1):
            crop = np.full((30, 80, 3), idx * 30, dtype=np.uint8)
            main.record_debug_top_crop(rec, sharp, idx, crop, max_crops=5)

        self.assertEqual(len(rec["top_crops"]), 5)
        self.assertEqual([item[0] for item in rec["top_crops"]], [130.0, 110.0, 95.0, 80.0, 55.0])

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "city_plate_debug.csv")
            debug_dir = os.path.join(tmp, "city_plate_debug")
            main.save_plate_debug_report(
                csv_path,
                debug_dir,
                stats,
                counted_ids={10},
                plate_votes={10: ("MH12AB1234", 0.95, 3)},
            )

            with open(csv_path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(
                rows[0],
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
                ],
            )
            self.assertEqual(
                rows[1][:14],
                ["10", "car", "450", "1", "15", "true", "MH12AB1234", "8", "7", "6", "5", "4", "4", "3"],
            )
            self.assertEqual(rows[1][14], "72;85;90;95;100;104")
            self.assertEqual(rows[1][15], "20.00;55.00;80.00;95.00;110.00;130.00")

            saved_crops = sorted(os.listdir(os.path.join(debug_dir, "10")))
            self.assertEqual(len(saved_crops), 5)
            self.assertTrue(saved_crops[0].startswith("rank1_f00006_s130.0"))

    def test_plate_box_padding_and_short_number(self):
        """Verify full-frame box padding and short-number '?' marking + CSV column."""
        # 10% width padding and 15% height padding, clamped to frame bounds
        self.assertEqual(
            main.expand_plate_box((100, 100, 200, 140), 0.10, 0.15, 1920, 1080),
            (90, 94, 210, 146),
        )
        self.assertEqual(
            main.expand_plate_box((2, 3, 102, 43), 0.10, 0.15, 110, 48),
            (0, 0, 110, 48),
        )

        # Short-number detection and '?' marking
        self.assertEqual(plate_utils.check_short_plate_number("MH02GJ200"), ("MH02GJ200?", True))
        self.assertEqual(plate_utils.check_short_plate_number("MH02FN65"), ("MH02FN65?", True))
        self.assertEqual(plate_utils.check_short_plate_number("MH02CV82?"), ("MH02CV82??", True))
        self.assertEqual(plate_utils.check_short_plate_number("MH02CV823?"), ("MH02CV823?", False))
        self.assertEqual(plate_utils.check_short_plate_number("MH43CM0359"), ("MH43CM0359", False))

        with tempfile.TemporaryDirectory() as tmp:
            final_csv = os.path.join(tmp, "plates_final.csv")
            events = [
                {"track_id": 1, "vehicle_type": "car", "direction": "up", "timestamp": 1.0},
                {"track_id": 2, "vehicle_type": "car", "direction": "up", "timestamp": 2.0},
            ]
            votes = {
                1: ("MH02GJ200?", 0.95, 5),
                2: ("MH43CM0359", 1.0, 5),
            }
            main.save_final_plates(
                final_csv, events, {}, votes, short_numbers={1: True, 2: False}
            )
            with open(final_csv, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[1][6], "MH02GJ200?")
            self.assertEqual(rows[1][9], "true")
            self.assertEqual(rows[2][6], "MH43CM0359")
            self.assertEqual(rows[2][9], "false")

    def test_track_merging_postprocessing(self):
        """Verify plate-based track merging with 1-char/'?' tolerance, frame gap, and re-voting."""
        from collections import Counter

        track_metadata = {
            73: {"classes": Counter({"car": 10}), "first_frame": 111, "last_frame": 173},
            103: {"classes": Counter({"truck": 4}), "first_frame": 153, "last_frame": 179},  # overlaps 73
            200: {"classes": Counter({"car": 8}), "first_frame": 230, "last_frame": 260},   # gap 230-179=51 <= 60, 1 char diff
            300: {"classes": Counter({"car": 8}), "first_frame": 400, "last_frame": 440},   # gap 400-260=140 > 60 -> separate
            400: {"classes": Counter({"bus": 5}), "first_frame": 120, "last_frame": 150},   # different plate -> separate
        }
        plate_votes = {
            73: ("MH14LL0646", 0.9, 3),
            103: ("MH14LL0646", 0.8, 1),
            200: ("MH14L?0648", 0.7, 1),   # '?' + 1 diff ('6' vs '8')
            300: ("MH14LL0646", 0.95, 3),
            400: ("MH01AB9999", 0.95, 3),
        }
        plate_readings = {
            73: [
                {"cleaned_text": "MH14LL0646", "ocr_confidence": 0.9, "is_valid": True},
                {"cleaned_text": "MH14LL0646", "ocr_confidence": 0.9, "is_valid": True},
                {"cleaned_text": "MH14LL0646", "ocr_confidence": 0.9, "is_valid": True},
            ],
            103: [
                {"cleaned_text": "MH14LL0646", "ocr_confidence": 0.8, "is_valid": True},
            ],
            200: [
                {"cleaned_text": "MH14LX0648", "ocr_confidence": 0.6, "is_valid": True},
            ],
            300: [
                {"cleaned_text": "MH14LL0646", "ocr_confidence": 0.95, "is_valid": True},
            ],
            400: [
                {"cleaned_text": "MH01AB9999", "ocr_confidence": 0.95, "is_valid": True},
            ],
        }

        merged = main.merge_vehicle_tracks(
            track_metadata,
            plate_votes,
            plate_readings,
            counted_ids={73},
            max_gap_frames=60,
        )
        self.assertEqual(len(merged), 3)

        # Group 1: tracks 73, 103, 200 merged; most common class 'car', counted True, re-voted MH14LL0646
        g1 = merged[0]
        self.assertEqual(g1["track_ids"], [73, 103, 200])
        self.assertEqual(g1["vehicle_class"], "car")
        self.assertEqual(g1["first_frame"], 111)
        self.assertEqual(g1["last_frame"], 260)
        self.assertTrue(g1["counted"])
        self.assertEqual(g1["voted_plate"], "MH14LL0646")
        self.assertEqual(g1["plate_readings_count"], 5)

        with tempfile.TemporaryDirectory() as tmp:
            out_csv = os.path.join(tmp, "vehicles_merged.csv")
            main.save_merged_vehicles_csv(out_csv, merged)
            with open(out_csv, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[1][0], "73;103;200")
            self.assertEqual(rows[1][1], "car")
            self.assertEqual(rows[1][5], "true")
            self.assertEqual(rows[1][6], "MH14LL0646")

    def test_vehicle_class_stabilization_and_finalization(self):
        """Accumulate confidence per class, require 3-reading lead to switch display, and finalize CSVs."""
        class_stats = {}

        # Track 1 starts as truck (1 reading), then gets 4 car readings:
        # switches displayed class only when car leads truck by 3 readings (4 - 1 = 3).
        self.assertEqual(
            main.update_track_class_stats(class_stats, 1, "truck", 0.55, min_lead=3),
            "truck",
        )
        self.assertEqual(
            main.update_track_class_stats(class_stats, 1, "car", 0.70, min_lead=3),
            "truck",
        )
        self.assertEqual(
            main.update_track_class_stats(class_stats, 1, "car", 0.70, min_lead=3),
            "truck",
        )
        self.assertEqual(
            main.update_track_class_stats(class_stats, 1, "car", 0.70, min_lead=3),
            "truck",
        )
        self.assertEqual(
            main.update_track_class_stats(class_stats, 1, "car", 0.70, min_lead=3),
            "car",
        )

        # Track 2 has 3 low-conf car readings (0.90) then 3 high-conf truck readings (2.40):
        # displayed class stays car (lead is 0 < 3), but final highest-confidence class is truck.
        for _ in range(3):
            disp = main.update_track_class_stats(class_stats, 2, "car", 0.30, min_lead=3)
            self.assertEqual(disp, "car")
        for _ in range(3):
            disp = main.update_track_class_stats(class_stats, 2, "truck", 0.80, min_lead=3)
            self.assertEqual(disp, "car")

        counted_events = [
            {"track_id": 1, "vehicle_type": "truck", "direction": "up", "timestamp": 1.0},
            {"track_id": 2, "vehicle_type": "car", "direction": "up", "timestamp": 2.0},
        ]
        vehicle_classes = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
        final_classes, counts = main.finalize_track_classes(
            class_stats, counted_events, vehicle_classes
        )
        self.assertEqual(final_classes[1], "car")
        self.assertEqual(final_classes[2], "truck")
        self.assertEqual(counts, {"car": 1, "motorcycle": 0, "bus": 0, "truck": 1})

        with tempfile.TemporaryDirectory() as tmp:
            events_csv = os.path.join(tmp, "events.csv")
            final_csv = os.path.join(tmp, "plates_final.csv")
            with open(events_csv, mode="w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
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
            main.save_event(events_csv, 1, "truck", "up", 1.0)
            main.save_event(events_csv, 2, "car", "up", 2.0)
            main.update_event_vehicle_types(events_csv, final_classes)
            main.save_final_plates(final_csv, counted_events, {}, {})

            with open(events_csv, newline="", encoding="utf-8") as f:
                ev_rows = list(csv.reader(f))
            with open(final_csv, newline="", encoding="utf-8") as f:
                fp_rows = list(csv.reader(f))
            self.assertEqual(ev_rows[1][1], "car")
            self.assertEqual(ev_rows[2][1], "truck")
            self.assertEqual(fp_rows[1][1], "car")
            self.assertEqual(fp_rows[2][1], "truck")


if __name__ == "__main__":
    unittest.main()
