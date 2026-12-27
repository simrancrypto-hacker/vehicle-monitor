"""Plate text cleaning, position-aware confusion fixing, validation, and annotation helpers."""

import csv
import os
import re
import cv2

import config


# Note: State codes should be checked against an official RTO list.
VALID_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
    "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
    "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
    "RJ", "SK", "TN", "TR", "TS", "TG", "UK", "UA", "UP", "WB",
}

STRICT_PLATE_PATTERN = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$")
RELAXED_PLATE_PATTERN = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{0,3}[0-9]{4}$")

# Baseline confusion maps (S0)
BASE_DIGIT_TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z"}
BASE_LETTER_TO_DIGIT = {"O": "0", "I": "1", "S": "5", "B": "8", "Z": "2"}

# Extra confusion maps (S4)
EXTRA_LETTER_TO_DIGIT = {
    **BASE_LETTER_TO_DIGIT,
    "A": "4",
    "G": "6",
    "L": "1",
    "T": "7",
    "Q": "0",
    "D": "0",
}
# State letters (positions 0-1): 0->O is NOT allowed and 1->L is only after first 2 digits
EXTRA_STATE_DIGIT_TO_LETTER = {
    "1": "I",
    "5": "S",
    "8": "B",
    "2": "Z",
    "4": "A",
    "6": "G",
}
# Series letters (after first 2 digits): 1->L, 4->A, 6->G apply
EXTRA_SERIES_DIGIT_TO_LETTER = {
    "0": "O",
    "1": "L",
    "5": "S",
    "8": "B",
    "2": "Z",
    "4": "A",
    "6": "G",
}

# Known single-letter lookalike pairs for state code correction (S5)
STATE_LOOKALIKE_PAIRS = [
    ("W", "M"),
    ("W", "H"),
    ("W", "N"),
    ("M", "H"),
    ("M", "N"),
    ("C", "G"),
    ("O", "D"),
    ("E", "A"),
    ("I", "T"),
    ("I", "L"),
]
STATE_LOOKALIKES = {}
for _a, _b in STATE_LOOKALIKE_PAIRS:
    STATE_LOOKALIKES.setdefault(_a, set()).add(_b)
    STATE_LOOKALIKES.setdefault(_b, set()).add(_a)


def clean_plate(text):
    """Convert text to uppercase and remove spaces and symbols."""
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def clean_plate_text(raw_text):
    """Alias for clean_plate kept for compatibility."""
    return clean_plate(raw_text)


def get_plate_pattern(relax_series_letters=False):
    """Return compiled regex for strict (1-3 series letters) or relaxed (0-3) pattern."""
    return RELAXED_PLATE_PATTERN if relax_series_letters else STRICT_PLATE_PATTERN


def get_allowed_lengths(relax_series_letters=False):
    """Return valid total plate lengths for the active pattern."""
    return (8, 9, 10, 11) if relax_series_letters else (9, 10, 11)


def fix_confusions_for_candidate(candidate, use_extra_confusions=False):
    """Apply position-aware digit/letter confusion fixes without inventing characters."""
    length = len(candidate)
    if length < 8:
        return candidate, 0

    chars = list(candidate)
    edits = 0

    if use_extra_confusions:
        state_map = EXTRA_STATE_DIGIT_TO_LETTER
        series_map = EXTRA_SERIES_DIGIT_TO_LETTER
        digit_map = EXTRA_LETTER_TO_DIGIT
    else:
        state_map = BASE_DIGIT_TO_LETTER
        series_map = BASE_DIGIT_TO_LETTER
        digit_map = BASE_LETTER_TO_DIGIT

    # Positions 0-1: state letters
    for i in (0, 1):
        new_ch = state_map.get(chars[i], chars[i])
        if new_ch != chars[i]:
            edits += 1
            chars[i] = new_ch

    # Positions 2-3: district digits
    for i in (2, 3):
        new_ch = digit_map.get(chars[i], chars[i])
        if new_ch != chars[i]:
            edits += 1
            chars[i] = new_ch

    # Middle 0-3 characters: series letters
    for i in range(4, length - 4):
        new_ch = series_map.get(chars[i], chars[i])
        if new_ch != chars[i]:
            edits += 1
            chars[i] = new_ch

    # Last 4 characters: registration digits
    for i in range(length - 4, length):
        new_ch = digit_map.get(chars[i], chars[i])
        if new_ch != chars[i]:
            edits += 1
            chars[i] = new_ch

    return "".join(chars), edits


def apply_state_code_check(plate_text):
    """Validate the 2-letter state code or replace via unambiguous lookalike match."""
    if len(plate_text) < 2:
        return plate_text, "uncertain"

    code = plate_text[:2]
    if code in VALID_STATE_CODES:
        return plate_text, "valid"

    # Find valid codes differing by exactly 1 known lookalike letter
    matches = []
    c0, c1 = code[0], code[1]
    for alt0 in STATE_LOOKALIKES.get(c0, ()):
        candidate = alt0 + c1
        if candidate in VALID_STATE_CODES:
            matches.append(candidate)
    for alt1 in STATE_LOOKALIKES.get(c1, ()):
        candidate = c0 + alt1
        if candidate in VALID_STATE_CODES:
            matches.append(candidate)

    unique_matches = sorted(set(matches))
    if len(unique_matches) == 1:
        return unique_matches[0] + plate_text[2:], "corrected"

    # Ambiguous (multiple matches) or unknown code: keep text and mark uncertain
    return plate_text, "uncertain"


def _evaluate_candidate(
    candidate,
    pattern,
    use_extra_confusions,
    use_state_code_check,
):
    """Fix confusions on one candidate string and check pattern and state code."""
    fixed, edits = fix_confusions_for_candidate(candidate, use_extra_confusions)
    if not pattern.fullmatch(fixed):
        return None

    if use_state_code_check:
        final_text, state_status = apply_state_code_check(fixed)
        if state_status == "valid":
            state_rank = 2
            state_edits = 0
        elif state_status == "corrected":
            state_rank = 1
            state_edits = 1
        else:
            state_rank = 0
            state_edits = 0
        is_valid = state_status in ("valid", "corrected")
    else:
        final_text = fixed
        state_status = "valid"
        state_rank = 2
        state_edits = 0
        is_valid = True

    score = (state_rank, -(edits + state_edits), len(final_text))
    return final_text, is_valid, state_status, score


def process_plate_text(
    raw_text,
    use_pattern_search=None,
    relax_series_letters=None,
    use_extra_confusions=None,
    use_state_code_check=None,
):
    """Clean OCR text, apply active cleaning rules, and return (cleaned, valid, status)."""
    if use_pattern_search is None:
        use_pattern_search = config.OCR_USE_PATTERN_SEARCH
    if relax_series_letters is None:
        relax_series_letters = config.OCR_RELAX_SERIES_LETTERS
    if use_extra_confusions is None:
        use_extra_confusions = config.OCR_USE_EXTRA_CONFUSIONS
    if use_state_code_check is None:
        use_state_code_check = config.OCR_USE_STATE_CODE_CHECK

    cleaned = clean_plate(raw_text)
    if not cleaned:
        return "", False, "invalid"

    pattern = get_plate_pattern(relax_series_letters)
    allowed_lengths = get_allowed_lengths(relax_series_letters)

    if use_pattern_search:
        best_result = None
        for length in allowed_lengths:
            if len(cleaned) < length:
                continue
            for start in range(len(cleaned) - length + 1):
                sub = cleaned[start : start + length]
                evaluated = _evaluate_candidate(
                    sub, pattern, use_extra_confusions, use_state_code_check
                )
                if evaluated is None:
                    continue
                final_text, is_valid, state_status, score = evaluated
                ranked_score = (*score, -start)
                if best_result is None or ranked_score > best_result[0]:
                    best_result = (ranked_score, final_text, is_valid, state_status)

        if best_result is not None:
            return best_result[1], best_result[2], best_result[3]

    # Whole-string check when pattern search is off or no substring matched
    if len(cleaned) in allowed_lengths:
        evaluated = _evaluate_candidate(
            cleaned, pattern, use_extra_confusions, use_state_code_check
        )
        if evaluated is not None:
            return evaluated[0], evaluated[1], evaluated[2]

        fixed, _ = fix_confusions_for_candidate(cleaned, use_extra_confusions)
        return fixed, False, "invalid"

    return cleaned, False, "invalid"


def validate_plate(
    text,
    use_pattern_search=None,
    relax_series_letters=None,
    use_extra_confusions=None,
    use_state_code_check=None,
):
    """Check whether text yields a valid Indian plate under the active rules."""
    _, is_valid, _ = process_plate_text(
        text,
        use_pattern_search=use_pattern_search,
        relax_series_letters=relax_series_letters,
        use_extra_confusions=use_extra_confusions,
        use_state_code_check=use_state_code_check,
    )
    return is_valid


def init_results_csv(csv_path):
    """Create the output CSV file with header columns."""
    parent = os.path.dirname(csv_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "image_name",
                "raw_text",
                "cleaned_text",
                "valid_format",
                "ocr_confidence",
                "state_status",
            ]
        )


def save_plate_result(
    csv_path,
    image_name,
    raw_text,
    cleaned_text,
    valid_format,
    ocr_confidence,
    state_status="",
):
    """Append one plate OCR result row to the CSV file."""
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                image_name,
                raw_text,
                cleaned_text,
                "true" if valid_format else "false",
                round(float(ocr_confidence), 4),
                state_status,
            ]
        )


def draw_plate_annotations(image, plate_annotations):
    """Draw detected plate bounding boxes with cleaned text labels above each box."""
    annotated = image.copy()

    for bbox, label_text, valid_format in plate_annotations:
        x1, y1, x2, y2 = bbox
        color = (0, 255, 0) if valid_format else (0, 165, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        display_text = label_text if label_text else "UNREADABLE"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(
            display_text, font, font_scale, thickness
        )

        label_y = max(y1, text_h + baseline + 8)
        cv2.rectangle(
            annotated,
            (x1, label_y - text_h - baseline - 6),
            (x1 + text_w + 8, label_y),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            display_text,
            (x1 + 4, label_y - baseline - 3),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    return annotated


VOTING_PLATE_PATTERN = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{1,4}$")


def is_valid_voting_plate(text):
    """Check 1-3 series letters, 1-4 registration digits, and valid state code."""
    return bool(
        text and VOTING_PLATE_PATTERN.fullmatch(text) and text[:2] in VALID_STATE_CODES
    )


def clean_for_voting(raw_text):
    """Clean OCR text and check whether it satisfies the voting plate format."""
    cleaned, _, _ = process_plate_text(raw_text)
    if is_valid_voting_plate(cleaned):
        return cleaned, True

    if cleaned and VOTING_PLATE_PATTERN.fullmatch(cleaned) and config.OCR_USE_STATE_CODE_CHECK:
        checked, status = apply_state_code_check(cleaned)
        if status in ("valid", "corrected"):
            return checked, is_valid_voting_plate(checked)

    return cleaned, False


def vote_plate_readings(readings, min_vote_share=None):
    """Vote character-by-character weighted by OCR confidence across valid readings."""
    if min_vote_share is None:
        min_vote_share = config.PLATE_VOTE_MIN_SHARE

    valid_readings = [r for r in readings if r.get("is_valid")]
    if not valid_readings:
        return "", 0.0, 0

    # Pick the most common plate length (break ties by total confidence, then length)
    by_length = {}
    for r in valid_readings:
        by_length.setdefault(len(r["cleaned_text"]), []).append(r)

    target_length = max(
        by_length.keys(),
        key=lambda length: (
            len(by_length[length]),
            sum(r["ocr_confidence"] for r in by_length[length]),
            length,
        ),
    )
    selected = by_length[target_length]

    voted_chars = []
    position_shares = []
    for pos in range(target_length):
        weights = {}
        for r in selected:
            ch = r["cleaned_text"][pos]
            weights[ch] = weights.get(ch, 0.0) + max(float(r["ocr_confidence"]), 1e-6)

        total_weight = sum(weights.values())
        best_char, best_weight = max(weights.items(), key=lambda kv: kv[1])
        share = best_weight / total_weight
        position_shares.append(share)
        voted_chars.append("?" if share < min_vote_share else best_char)

    avg_share = round(sum(position_shares) / target_length, 4)
    return "".join(voted_chars), avg_share, len(valid_readings)


def check_short_plate_number(voted_plate):
    """Mark voted plate uncertain with '?' if trailing number part has < 4 digits."""
    if not voted_plate:
        return "", False

    last_letter_idx = None
    for idx in range(4, len(voted_plate)):
        if voted_plate[idx].isalpha():
            last_letter_idx = idx

    if last_letter_idx is None:
        return voted_plate, False

    number_part = voted_plate[last_letter_idx + 1 :]
    if len(number_part) < 4:
        return f"{voted_plate}?", True

    return voted_plate, False


