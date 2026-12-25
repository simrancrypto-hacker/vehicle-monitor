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
            speeds = {7: 42.3}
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
                    "plate_text",
                    "plate_confidence",
                    "plate_readings_count",
                ],
            )
            self.assertEqual(
                rows[1], ["7", "car", "down", "1.25", "42.3", "HR26DK8009", "0.96", "4"]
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


if __name__ == "__main__":
    unittest.main()
