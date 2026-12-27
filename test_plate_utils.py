"""Unit tests for position-aware plate cleaning and 8-11 character pattern search."""

import unittest

import plate_utils


class TestPlateUtils(unittest.TestCase):
    """Verify 8-11 character plate support and preservation of valid plates."""

    def test_valid_plates_accepted_and_unchanged(self):
        """Each valid 8-10 char plate is accepted and left unchanged."""
        valid_plates = [
            "ML064696",    # 8 chars, 0 series letters
            "WB171717",    # 8 chars, 0 series letters
            "AP04M7627",   # 9 chars, 1 series letter
            "DL01AB1234",  # 10 chars, 2 series letters
            "AP31DT9378",  # 10 chars, 2 series letters
            "MH12ABC1234", # 11 chars, 3 series letters
        ]

        for plate in valid_plates:
            with self.subTest(plate=plate):
                fixed, edits = plate_utils.fix_confusions_for_candidate(
                    plate, use_extra_confusions=True
                )
                self.assertEqual(fixed, plate)
                self.assertEqual(edits, 0)

                cleaned, is_valid, status = plate_utils.process_plate_text(
                    plate,
                    use_pattern_search=True,
                    relax_series_letters=True,
                    use_extra_confusions=True,
                    use_state_code_check=True,
                )
                self.assertEqual(cleaned, plate)
                self.assertTrue(is_valid)
                self.assertEqual(status, "valid")
                self.assertTrue(
                    plate_utils.validate_plate(
                        plate,
                        use_pattern_search=True,
                        relax_series_letters=True,
                        use_extra_confusions=True,
                        use_state_code_check=True,
                    )
                )

    def test_pattern_search_extracts_8_to_11_char_plates(self):
        """Pattern search finds 0, 1, 2, and 3 series-letter plates inside noisy text."""
        cases = [
            ("IND ML064696 X", "ML064696"),
            ("XX WB171717 YY", "WB171717"),
            ("99 AP04M7627 11", "AP04M7627"),
            ("IND DL01AB1234", "DL01AB1234"),
            ("F AP31DT9378 Z", "AP31DT9378"),
            ("IND MH12ABC1234", "MH12ABC1234"),
        ]

        for raw_text, expected in cases:
            with self.subTest(raw_text=raw_text):
                cleaned, is_valid, _ = plate_utils.process_plate_text(
                    raw_text,
                    use_pattern_search=True,
                    relax_series_letters=True,
                    use_extra_confusions=True,
                    use_state_code_check=True,
                )
                self.assertEqual(cleaned, expected)
                self.assertTrue(is_valid)


if __name__ == "__main__":
    unittest.main()
