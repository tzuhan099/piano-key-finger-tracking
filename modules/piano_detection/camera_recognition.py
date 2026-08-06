"""Real-time piano-key labelling with manual perspective calibration.

This module is intentionally independent from the original connected-component
demo.  Camera images rarely contain closed contours around every white key, so
it rectifies the keyboard first and tracks vertical key boundaries over time.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config.settings import (  # noqa: E402
    DEFAULT_ANALYZE_EVERY,
    DEFAULT_OUTPUT_CSV,
    DEFAULT_OUTPUT_JSON,
    DEFAULT_OUTPUT_VIDEO,
    DEFAULT_PRESSURE_BASELINE_SAMPLES,
    DEFAULT_PRESSURE_HOST,
    DEFAULT_PRESSURE_PORT,
    DEFAULT_PRESSURE_THRESHOLD,
    BLACK_KEY_MAX_SHIFT,
    KEYBOARD_BRIGHTNESS_THRESHOLD,
    KEYBOARD_CALIBRATION_FRAMES,
    KEYBOARD_MIN_BRIGHT_FRACTION,
    KEY_BOUNDARY_MAX_SHIFT,
    KEY_BOUNDARY_REFINEMENT,
    INPUT_DIR,
    MODEL_PATH,
    OUTPUT_DIR,
)
from modules.finger_tracking import HandTracker  # noqa: E402
from modules.pressure_receiver import PressureReceiver, apply_pressure  # noqa: E402


NOTE_NAMES = ("C", "D", "E", "F", "G", "A", "B")


def read_image(path: Path | str) -> np.ndarray | None:
    """Read an image from a path that may contain non-ASCII characters."""
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def write_image(path: Path | str, image: np.ndarray) -> bool:
    """Write an image to a path that may contain non-ASCII characters."""
    path = Path(path)
    extension = path.suffix or ".jpg"
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        return False
    try:
        encoded.tofile(str(path))
    except OSError:
        return False
    return True


def parse_note(note: str) -> tuple[str, int]:
    note = note.strip().upper()
    if len(note) < 2 or note[0] not in NOTE_NAMES:
        raise argparse.ArgumentTypeError("音名格式必須像 A0、C4 或 F3")
    try:
        octave = int(note[1:])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("音名格式必須像 A0、C4 或 F3") from exc
    return note[0], octave


def make_white_note_names(first_note: str, count: int) -> list[str]:
    name, octave = parse_note(first_note)
    index = NOTE_NAMES.index(name)
    result = []
    for _ in range(count):
        result.append(f"{NOTE_NAMES[index]}{octave}")
        index += 1
        if index == len(NOTE_NAMES):
            index = 0
            octave += 1
    return result


def order_quad(points: np.ndarray) -> np.ndarray:
    """Return four points in TL, TR, BR, BL order."""
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (4, 2):
        raise ValueError("Perspective calibration needs exactly four points")
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    ordered = np.roll(ordered, -start, axis=0)
    # After TL, the clockwise sequence must visit TR before BL.
    if ordered[1, 0] < ordered[-1, 0]:
        ordered = np.concatenate([ordered[:1], ordered[:0:-1]], axis=0)
    return ordered.astype(np.float32)


def perspective_matrix(
    points: np.ndarray, output_width: int, output_height: int
) -> np.ndarray:
    source = np.asarray(points, dtype=np.float32)
    if source.shape != (4, 2):
        raise ValueError("Perspective calibration needs exactly four points")
    destination = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(source, destination)


def score_rectified_keyboard_geometry(
    frame: np.ndarray,
    points: np.ndarray,
    white_key_count: int = 52,
) -> tuple[float, dict[str, float]]:
    """Score a quad by seam straightness, width regularity and white coverage."""
    score_width, score_height = 1040, 220
    matrix = perspective_matrix(points, score_width, score_height)
    keyboard = cv2.warpPerspective(
        frame, matrix, (score_width, score_height)
    )
    keyboard = normalize_keyboard_orientation(keyboard)
    gray = cv2.cvtColor(keyboard, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gradient_x = np.abs(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    )

    # Both bands are below normal black-key tips. A true perspective
    # rectification makes the same white seams occur at the same x positions.
    bands = ((0.60, 0.72), (0.80, 0.93))
    profiles = []
    for top_fraction, bottom_fraction in bands:
        top = int(round(score_height * top_fraction))
        bottom = int(round(score_height * bottom_fraction))
        profiles.append(gradient_x[top:bottom].mean(axis=0))

    nominal = np.linspace(0, score_width - 1, white_key_count + 1)
    spacing = (score_width - 1) / white_key_count
    radius = max(3, int(round(spacing * 0.38)))

    def seam_positions(profile: np.ndarray) -> np.ndarray:
        positions = nominal.copy()
        for index in range(1, white_key_count):
            center = int(round(nominal[index]))
            left = max(1, center - radius)
            right = min(score_width - 1, center + radius + 1)
            positions[index] = left + int(np.argmax(profile[left:right]))
        return positions

    upper_seams = seam_positions(profiles[0])
    lower_seams = seam_positions(profiles[1])
    upper_profile = profiles[0].astype(np.float64)
    lower_profile = profiles[1].astype(np.float64)
    upper_profile -= upper_profile.mean()
    lower_profile -= lower_profile.mean()
    profile_norm = float(
        np.linalg.norm(upper_profile) * np.linalg.norm(lower_profile)
    )
    edge_coherence = (
        float(np.dot(upper_profile, lower_profile) / profile_norm)
        if profile_norm > 1e-9
        else 0.0
    )
    seam_drift = float(
        np.median(np.abs(upper_seams[1:-1] - lower_seams[1:-1]))
        / spacing
    )
    combined_seams = (upper_seams + lower_seams) * 0.5
    key_widths = np.diff(combined_seams)
    width_variation = float(
        np.median(np.abs(key_widths - np.median(key_widths))) / spacing
    )

    white_band = gray[
        int(score_height * 0.58) : int(score_height * 0.94),
        int(score_width * 0.02) : int(score_width * 0.98),
    ]
    white_coverage = float(np.mean(white_band >= 155))
    bottom_band = gray[
        int(score_height * 0.86) :,
        int(score_width * 0.02) : int(score_width * 0.98),
    ]
    dark_bottom = float(np.mean(bottom_band < 75))
    span_band = gray[
        int(score_height * 0.60) : int(score_height * 0.90)
    ]
    span_profile = np.percentile(span_band, 70, axis=0)
    span_threshold = float(
        np.clip(np.median(span_profile) * 0.75, 150.0, 195.0)
    )
    bright_columns = (span_profile >= span_threshold).astype(np.uint8)
    bright_columns = cv2.morphologyEx(
        bright_columns[None, :],
        cv2.MORPH_CLOSE,
        np.ones((1, 11), dtype=np.uint8),
    )[0]
    span_changes = np.diff(
        np.r_[0, bright_columns, 0].astype(np.int16)
    )
    span_lengths = [
        int(end - start)
        for start, end in zip(
            np.flatnonzero(span_changes == 1),
            np.flatnonzero(span_changes == -1),
        )
    ]
    horizontal_coverage = (
        max(span_lengths) / float(score_width) if span_lengths else 0.0
    )
    span_tracker = PianoKeyTracker(white_key_count, "A0")
    detected_left, detected_right = span_tracker._keyboard_span(gray)
    detected_key_coverage = float(
        (detected_right - detected_left + 1) / score_width
    )
    score = (
        white_coverage * 2.2
        + horizontal_coverage * 3.2
        + detected_key_coverage * 5.0
        + edge_coherence * 4.5
        - seam_drift * 3.4
        - width_variation * 2.0
        - dark_bottom * 1.2
        - max(0.0, 0.94 - detected_key_coverage) * 8.0
    )
    return score, {
        "seam_drift": seam_drift,
        "width_variation": width_variation,
        "white_coverage": white_coverage,
        "dark_bottom": dark_bottom,
        "horizontal_coverage": horizontal_coverage,
        "detected_key_coverage": detected_key_coverage,
        "edge_coherence": edge_coherence,
    }


def optimize_keyboard_corners(
    frame: np.ndarray,
    points: np.ndarray,
    white_key_count: int = 52,
) -> tuple[np.ndarray, dict[str, float]]:
    """Search both end depths and retain the best keyboard geometry."""
    base = np.asarray(points, dtype=np.float32)
    left_depth = base[3] - base[0]
    right_depth = base[2] - base[1]
    if min(
        float(np.linalg.norm(left_depth)),
        float(np.linalg.norm(right_depth)),
    ) < 10.0:
        score, details = score_rectified_keyboard_geometry(
            frame, base, white_key_count
        )
        details.update(
            {
                "score": score,
                "left_top_shift": 0.0,
                "left_bottom_shift": 0.0,
                "right_top_shift": 0.0,
                "right_bottom_shift": 0.0,
            }
        )
        return base, details

    best_points = base.copy()
    best_score, best_details = score_rectified_keyboard_geometry(
        frame, best_points, white_key_count
    )
    best_left_top_shift = 0.0
    best_left_bottom_shift = 0.0
    best_top_shift = 0.0
    best_bottom_shift = 0.0

    shifts = (-0.18, -0.09, 0.0, 0.09, 0.18)
    # Optimise the left end first. Each corner moves only along its local
    # key-depth direction, so the keyboard length cannot drift sideways.
    for top_shift in shifts:
        for bottom_shift in shifts:
            if top_shift == 0.0 and bottom_shift == 0.0:
                continue
            candidate = base.copy()
            candidate[0] += left_depth * top_shift
            candidate[3] += left_depth * bottom_shift
            candidate_score, candidate_details = (
                score_rectified_keyboard_geometry(
                    frame, candidate, white_key_count
                )
            )
            if candidate_score > best_score:
                best_score = candidate_score
                best_points = candidate
                best_details = candidate_details
                best_left_top_shift = top_shift
                best_left_bottom_shift = bottom_shift

    # Then optimise the right end while retaining the best left end.
    right_base = best_points.copy()
    for top_shift in shifts:
        for bottom_shift in shifts:
            candidate = right_base.copy()
            candidate[1] += right_depth * top_shift
            candidate[2] += right_depth * bottom_shift
            candidate_score, candidate_details = (
                score_rectified_keyboard_geometry(
                    frame, candidate, white_key_count
                )
            )
            if candidate_score > best_score:
                best_score = candidate_score
                best_points = candidate
                best_details = candidate_details
                best_top_shift = top_shift
                best_bottom_shift = bottom_shift
    best_details = dict(best_details)
    best_details.update(
        {
            "score": float(best_score),
            "left_top_shift": float(best_left_top_shift),
            "left_bottom_shift": float(best_left_bottom_shift),
            "right_top_shift": float(best_top_shift),
            "right_bottom_shift": float(best_bottom_shift),
        }
    )
    return best_points.astype(np.float32), best_details


def expand_oblique_keyboard_depth(
    points: np.ndarray, ratio: float = 0.12
) -> np.ndarray:
    """Add depth margin so an imperfect oblique quad cannot clip key tips."""
    expanded = np.asarray(points, dtype=np.float32).copy()
    left_depth = expanded[3] - expanded[0]
    right_depth = expanded[2] - expanded[1]
    expanded[0] -= left_depth * ratio
    expanded[1] -= right_depth * ratio
    expanded[2] += right_depth * ratio
    expanded[3] += left_depth * ratio
    return expanded


def refine_corners_to_white_key_bed(
    frame: np.ndarray,
    points: np.ndarray,
    enforce_parallel: bool = True,
) -> np.ndarray | None:
    """Find both white-key edges without being clipped by the initial quad."""
    search_points = expand_oblique_keyboard_depth(points, ratio=0.80)
    search_width, search_height = 1000, 400
    matrix = perspective_matrix(
        search_points, search_width, search_height
    )
    search = cv2.warpPerspective(
        frame, matrix, (search_width, search_height)
    )
    gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)

    # The 90th percentile ignores black keys while retaining the surrounding
    # white-key surface.  Analyse the two ends independently because an
    # oblique camera makes their upper/lower edges occur at different depths.
    edge_ranges: list[tuple[int, int]] = []
    vertical_confidences: list[tuple[float, float]] = []
    for start_x, end_x in ((20, 150), (850, 980)):
        profile = np.percentile(gray[:, start_x:end_x], 90, axis=1)
        threshold = float(
            np.clip(np.percentile(profile, 55), 145.0, 210.0)
        )
        is_white = (profile >= threshold).astype(np.uint8)
        is_white = cv2.morphologyEx(
            is_white[:, None],
            cv2.MORPH_CLOSE,
            np.ones((17, 1), dtype=np.uint8),
        )[:, 0]
        transitions = np.diff(
            np.r_[0, is_white, 0].astype(np.int16)
        )
        starts = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1)
        candidates = []
        for start, end in zip(starts, ends):
            length = int(end - start)
            overlap = max(0, min(int(end), 285) - max(int(start), 115))
            if length >= 40 and overlap >= 20:
                candidates.append((overlap, length, int(start), int(end)))
        if not candidates:
            return None
        _overlap, _length, top, bottom = max(candidates)
        edge_ranges.append((top, bottom))
        inside = max(4, min(14, (bottom - top) // 5))
        top_inside = float(np.mean(profile[top : top + inside]))
        top_outside = float(np.mean(profile[max(0, top - inside) : top]))
        bottom_inside = float(np.mean(profile[bottom - inside : bottom]))
        bottom_outside = float(
            np.mean(profile[bottom : min(search_height, bottom + inside)])
        )
        vertical_confidences.append(
            (
                float(np.clip((top_inside - top_outside) / 80.0, 0, 1)),
                float(
                    np.clip(
                        (bottom_inside - bottom_outside) / 80.0, 0, 1
                    )
                ),
            )
        )

    left, right = edge_ranges
    # Locate the first and last white key as well.  A high depth percentile
    # remains bright even in columns containing a black key, whereas the dark
    # end blocks and empty area outside the keyboard do not.
    column_score = np.zeros(search_width, dtype=np.float32)
    for x in range(search_width):
        fraction = x / float(search_width - 1)
        top_y = int(round(left[0] + (right[0] - left[0]) * fraction)) + 5
        bottom_y = (
            int(round(left[1] + (right[1] - left[1]) * fraction)) - 5
        )
        values = gray[
            max(0, top_y) : min(search_height, bottom_y), x
        ]
        if values.size >= 6:
            column_score[x] = float(np.percentile(values, 85))
    column_threshold = float(
        np.clip(
            np.percentile(column_score[50:950], 35),
            145.0,
            205.0,
        )
    )
    white_columns = (column_score >= column_threshold).astype(np.uint8)
    white_columns = cv2.morphologyEx(
        white_columns[None, :],
        cv2.MORPH_CLOSE,
        np.ones((1, 9), dtype=np.uint8),
    )[0]
    transitions = np.diff(
        np.r_[0, white_columns, 0].astype(np.int16)
    )
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    horizontal_runs = [
        (int(end - start), int(start), int(end - 1))
        for start, end in zip(starts, ends)
        if end - start >= search_width * 0.55
    ]
    if not horizontal_runs:
        return None
    _length, fallback_left_x, fallback_right_x = max(horizontal_runs)

    def edge_y(edge: tuple[int, int], x: int) -> float:
        fraction = x / float(search_width - 1)
        return float(edge[0] + (edge[1] - edge[0]) * fraction)

    def horizontal_extent_at_depth(
        depth: float,
    ) -> tuple[int, int, float, float] | None:
        profile = np.zeros(search_width, dtype=np.float32)
        for x in range(search_width):
            top_y = edge_y((left[0], right[0]), x)
            bottom_y = edge_y((left[1], right[1]), x)
            y = int(round(top_y + (bottom_y - top_y) * depth))
            values = gray[max(0, y - 4) : min(search_height, y + 5), x]
            if values.size:
                profile[x] = float(np.percentile(values, 80))
        threshold = float(
            np.clip(np.percentile(profile[50:950], 35), 145.0, 205.0)
        )
        active = (profile >= threshold).astype(np.uint8)
        active = cv2.morphologyEx(
            active[None, :],
            cv2.MORPH_CLOSE,
            np.ones((1, 13), dtype=np.uint8),
        )[0]
        changes = np.diff(np.r_[0, active, 0].astype(np.int16))
        runs = [
            (int(end - start), int(start), int(end - 1))
            for start, end in zip(
                np.flatnonzero(changes == 1),
                np.flatnonzero(changes == -1),
            )
            if end - start >= search_width * 0.55
        ]
        if not runs:
            return None
        _run_length, start, end = max(runs)
        sample = max(5, min(18, (end - start) // 20))
        left_inside = float(np.mean(profile[start : start + sample]))
        left_outside = float(
            np.mean(profile[max(0, start - sample) : start])
        )
        right_inside = float(np.mean(profile[end - sample + 1 : end + 1]))
        right_outside = float(
            np.mean(
                profile[
                    end + 1 : min(search_width, end + 1 + sample)
                ]
            )
        )
        left_confidence = float(
            np.clip((left_inside - left_outside) / 80.0, 0, 1)
        )
        right_confidence = float(
            np.clip((right_inside - right_outside) / 80.0, 0, 1)
        )
        return start, end, left_confidence, right_confidence

    upper_extent = horizontal_extent_at_depth(0.18)
    lower_extent = horizontal_extent_at_depth(0.62)
    if upper_extent is None:
        upper_extent = (
            fallback_left_x,
            fallback_right_x,
            0.20,
            0.20,
        )
    if lower_extent is None:
        lower_extent = (
            fallback_left_x,
            fallback_right_x,
            0.20,
            0.20,
        )
    (
        upper_left_x,
        upper_right_x,
        upper_left_confidence,
        upper_right_confidence,
    ) = upper_extent
    (
        lower_left_x,
        lower_right_x,
        lower_left_confidence,
        lower_right_confidence,
    ) = lower_extent
    maximum_endpoint_shift = int(search_width * 0.04)
    if abs(upper_left_x - fallback_left_x) > maximum_endpoint_shift:
        upper_left_x = fallback_left_x
        upper_left_confidence *= 0.35
    if abs(lower_left_x - fallback_left_x) > maximum_endpoint_shift:
        lower_left_x = fallback_left_x
        lower_left_confidence *= 0.35
    if abs(upper_right_x - fallback_right_x) > maximum_endpoint_shift:
        upper_right_x = fallback_right_x
        upper_right_confidence *= 0.35
    if abs(lower_right_x - fallback_right_x) > maximum_endpoint_shift:
        lower_right_x = fallback_right_x
        lower_right_confidence *= 0.35

    rectified = np.array(
        [
            [
                upper_left_x,
                edge_y((left[0], right[0]), upper_left_x),
            ],
            [
                upper_right_x,
                edge_y((left[0], right[0]), upper_right_x),
            ],
            [
                lower_right_x,
                edge_y((left[1], right[1]), lower_right_x),
            ],
            [
                lower_left_x,
                edge_y((left[1], right[1]), lower_left_x),
            ],
        ],
        dtype=np.float32,
    )
    inverse = np.linalg.inv(matrix)
    refined = cv2.perspectiveTransform(
        rectified[None, :, :], inverse
    )[0]
    left_vertical, right_vertical = vertical_confidences
    corner_confidences = np.array(
        [
            (upper_left_confidence + left_vertical[0]) * 0.5,
            (upper_right_confidence + right_vertical[0]) * 0.5,
            (lower_right_confidence + right_vertical[1]) * 0.5,
            (lower_left_confidence + left_vertical[1]) * 0.5,
        ],
        dtype=np.float32,
    )
    left_edge_confidence = float(
        (corner_confidences[0] + corner_confidences[3]) * 0.5
    )
    right_edge_confidence = float(
        (corner_confidences[1] + corner_confidences[2]) * 0.5
    )

    # Use the more trustworthy short edge as the slope/length reference.
    # On the other edge preserve its stronger corner and derive only its
    # weaker corner, so a single glare- or black-key-contaminated sample
    # cannot skew the whole quadrilateral.
    if enforce_parallel:
        if left_edge_confidence >= right_edge_confidence:
            reference = refined[3] - refined[0]
            if corner_confidences[1] >= corner_confidences[2]:
                refined[2] = refined[1] + reference
            else:
                refined[1] = refined[2] - reference
        else:
            reference = refined[2] - refined[1]
            if corner_confidences[0] >= corner_confidences[3]:
                refined[3] = refined[0] + reference
            else:
                refined[0] = refined[3] - reference
    original_area = abs(float(cv2.contourArea(points.astype(np.float32))))
    refined_area = abs(float(cv2.contourArea(refined)))
    if not (original_area * 0.45 <= refined_area <= original_area * 2.40):
        return None
    return refined.astype(np.float32)


def _dominant_rotation(gray: np.ndarray) -> float | None:
    """Estimate a strong non-horizontal scene angle from long edges."""
    height, width = gray.shape
    normalized = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    edges = cv2.Canny(normalized, 45, 135)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(60, width // 18),
        minLineLength=int(np.hypot(width, height) * 0.22),
        maxLineGap=max(25, width // 35),
    )
    if lines is None:
        return None
    samples = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        angle = float(np.degrees(np.arctan2(dy, dx)))
        while angle <= -90:
            angle += 180
        while angle > 90:
            angle -= 180
        if 12 <= abs(angle) <= 65:
            samples.append((angle, length))
    if not samples:
        return None

    # Pick the strongest 2-degree orientation bin, then average its members.
    bins: dict[int, float] = {}
    for angle, length in samples:
        key = int(round(angle / 2.0))
        bins[key] = bins.get(key, 0.0) + length
    strongest = max(bins, key=bins.get)
    nearby = [
        (angle, length)
        for angle, length in samples
        if abs(angle - strongest * 2.0) <= 3.0
    ]
    return sum(angle * length for angle, length in nearby) / sum(
        length for _angle, length in nearby
    )


def _rotate_expanded(
    frame: np.ndarray, angle: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate without clipping and return image plus source-to-output matrix."""
    height, width = frame.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])
    output_width = int(height * sine + width * cosine)
    output_height = int(height * cosine + width * sine)
    matrix[0, 2] += output_width / 2.0 - center[0]
    matrix[1, 2] += output_height / 2.0 - center[1]
    rotated = cv2.warpAffine(
        frame,
        matrix,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, matrix


def _fit_keyboard_bottom(
    gray: np.ndarray, bounds: tuple[int, int, int, int]
) -> tuple[float, float] | None:
    """Fit y = slope*x + intercept to local white-to-dark transitions."""
    x, y, box_width, box_height = bounds
    image_height, image_width = gray.shape
    search_top = max(1, y + int(box_height * 0.52))
    search_bottom = min(
        image_height - 2, y + int(box_height * 1.18)
    )
    if search_bottom - search_top < 12:
        return None

    samples = []
    radius = max(2, box_width // 220)
    for center_x in np.linspace(
        x + box_width * 0.04, x + box_width * 0.96, 31
    ):
        center_x = int(round(center_x))
        left = max(0, center_x - radius)
        right = min(image_width, center_x + radius + 1)
        profile = gray[search_top:search_bottom, left:right].mean(axis=1)
        profile = cv2.GaussianBlur(
            profile.astype(np.float32).reshape(-1, 1), (1, 9), 0
        ).ravel()
        gradient = np.gradient(profile)
        index = int(np.argmin(gradient))
        drop_strength = float(-gradient[index])
        if drop_strength >= 3.5:
            samples.append((float(center_x), float(search_top + index)))
    if len(samples) < 10:
        return None

    points = np.array(samples, dtype=np.float64)
    median_y = float(np.median(points[:, 1]))
    mad_y = float(np.median(np.abs(points[:, 1] - median_y)))
    keep = np.abs(points[:, 1] - median_y) <= max(
        7.0, 2.5 * max(mad_y, 1.0)
    )
    if int(keep.sum()) < 8:
        return None
    slope, intercept = np.polyfit(points[keep, 0], points[keep, 1], 1)
    if abs(float(slope)) > 0.18:
        return None
    return float(slope), float(intercept)


def detect_keyboard_corners(
    frame: np.ndarray, allow_rotation: bool = True
) -> np.ndarray | None:
    """Automatically locate a long, light piano key bed."""
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # White keys are bright and have little colour saturation.
    minimum_value = 160 if not allow_rotation else 105
    mask = cv2.inRange(hsv, (0, 0, minimum_value), (179, 100, 255))
    close_width = max(7, width // 70)
    close_height = max(3, height // 300)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((close_height, close_width), dtype=np.uint8),
    )
    if allow_rotation:
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
        )
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    best_score = 0.0
    best_box = None
    best_bounds = None
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if box_height == 0:
            continue
        aspect = box_width / box_height
        area_ratio = (box_width * box_height) / float(width * height)
        if (
            aspect < 3.2
            or box_width < width * 0.45
            # Oblique close-ups can occupy over half of the video height.
            or not (height * 0.06 <= box_height <= height * 0.68)
            or area_ratio < 0.025
        ):
            continue
        rectangularity = cv2.contourArea(contour) / float(box_width * box_height)
        score = box_width * aspect * max(rectangularity, 0.15)
        if score > best_score:
            rectangle = cv2.minAreaRect(contour)
            candidate_box = cv2.boxPoints(rectangle)
            hull = cv2.convexHull(contour)
            perimeter = cv2.arcLength(hull, True)
            for epsilon_ratio in np.linspace(0.01, 0.08, 15):
                polygon = cv2.approxPolyDP(
                    hull, float(epsilon_ratio * perimeter), True
                )
                if len(polygon) == 4:
                    candidate_box = polygon[:, 0].astype(np.float32)
                    break
            best_box = candidate_box
            best_bounds = (x, y, box_width, box_height)
            best_score = score

    if best_box is not None:
        ordered = order_quad(best_box)
        x, y, box_width, box_height = best_bounds
        # The first and last white keys are often split from the main bright
        # contour by the end cheeks or the outermost black keys. Recover the
        # small missing portions before perspective rectification.
        horizontal_margin = box_width * 0.022
        ordered[0, 0] = max(0.0, ordered[0, 0] - horizontal_margin)
        ordered[3, 0] = max(0.0, ordered[3, 0] - horizontal_margin)
        ordered[1, 0] = min(width - 1.0, ordered[1, 0] + horizontal_margin)
        ordered[2, 0] = min(width - 1.0, ordered[2, 0] + horizontal_margin)
        row_brightness = (
            gray[y : y + box_height, x : x + box_width] > 175
        ).mean(axis=1)
        # A true lower white-key row is bright across most of the keyboard.
        # A light-grey/black front rail may still pass the colour mask in
        # roughly a third of the columns, so require a clear majority.
        key_rows = row_brightness >= 0.55
        changes = np.diff(
            np.pad(key_rows, (1, 1), constant_values=False).astype(int)
        )
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0] - 1
        if len(starts):
            run_index = int(np.argmax(ends - starts))
            detected_bottom = y + int(ends[run_index])
            current_bottom = float((ordered[2, 1] + ordered[3, 1]) / 2.0)
            # Side panels can make the contour taller than the actual keys.
            # Move only the lower two corners so rotation is preserved.
            if detected_bottom < current_bottom:
                correction = current_bottom - detected_bottom
                ordered[2, 1] -= correction
                ordered[3, 1] -= correction

            # In the lower white-key band there are no black keys. Use its
            # longest bright horizontal run to distinguish the actual key bed
            # from dark end cheeks, instead of relying on a fixed side margin.
            horizontal_search_margin = int(box_width * 0.06)
            search_left = max(0, x - horizontal_search_margin)
            search_right = min(width, x + box_width + horizontal_search_margin)
            band_top = max(y, detected_bottom - int(box_height * 0.28))
            band_bottom = max(band_top + 1, detected_bottom - int(box_height * 0.05))
            column_brightness = (
                gray[band_top:band_bottom, search_left:search_right] > 145
            ).mean(axis=0).astype(np.float32)
            smooth_width = max(5, int((box_width / 52.0) * 0.55) | 1)
            column_brightness = cv2.GaussianBlur(
                column_brightness.reshape(1, -1), (smooth_width, 1), 0
            ).ravel()
            bright_columns = column_brightness >= 0.48
            column_changes = np.diff(
                np.pad(bright_columns, (1, 1), constant_values=False).astype(int)
            )
            column_starts = np.where(column_changes == 1)[0]
            column_ends = np.where(column_changes == -1)[0] - 1
            if len(column_starts):
                column_run = int(np.argmax(column_ends - column_starts))
                detected_left = search_left + int(column_starts[column_run])
                detected_right = search_left + int(column_ends[column_run])
                if (
                    allow_rotation
                    and detected_right - detected_left >= width * 0.45
                ):
                    ordered[0, 0] = detected_left
                    ordered[3, 0] = detected_left
                    ordered[1, 0] = detected_right
                    ordered[2, 0] = detected_right

        if not allow_rotation:
            current_width = float(
                (
                    np.linalg.norm(ordered[1] - ordered[0])
                    + np.linalg.norm(ordered[2] - ordered[3])
                )
                / 2.0
            )
            current_height = float(
                (
                    np.linalg.norm(ordered[3] - ordered[0])
                    + np.linalg.norm(ordered[2] - ordered[1])
                )
                / 2.0
            )
            target_height = current_width / 8.5
            if current_height < target_height:
                expansion = (target_height - current_height) / 2.0
                ordered[0, 1] -= expansion
                ordered[1, 1] -= expansion
                ordered[2, 1] += expansion
                ordered[3, 1] += expansion

            # Refine the two side edges from the many white-key separator
            # lines. Their perspective slope is more accurate than the outer
            # brightness contour.
            y_top = float((ordered[0, 1] + ordered[1, 1]) / 2.0)
            y_bottom = float((ordered[2, 1] + ordered[3, 1]) / 2.0)
            region_top = max(0, int(np.floor(y_top)))
            region_bottom = min(height, int(np.ceil(y_bottom)) + 1)
            if region_bottom - region_top >= 40:
                edges = cv2.Canny(
                    gray[region_top:region_bottom], 45, 135
                )
                lines = cv2.HoughLinesP(
                    edges,
                    1,
                    np.pi / 180,
                    threshold=25,
                    minLineLength=max(25, int((y_bottom - y_top) * 0.3)),
                    maxLineGap=12,
                )
                projected = []
                if lines is not None:
                    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
                        y1 += region_top
                        y2 += region_top
                        dy = y2 - y1
                        dx = x2 - x1
                        if abs(dy) < 20 or abs(dy) < abs(dx) * 0.8:
                            continue
                        x_at_top = x1 + (y_top - y1) * dx / dy
                        x_at_bottom = x1 + (y_bottom - y1) * dx / dy
                        midpoint = (x_at_top + x_at_bottom) / 2.0
                        if (
                            ordered[:, 0].min() - current_width * 0.05
                            <= midpoint
                            <= ordered[:, 0].max() + current_width * 0.05
                        ):
                            projected.append((x_at_top, x_at_bottom))
                if len(projected) >= 12:
                    top_values = np.array([item[0] for item in projected])
                    bottom_values = np.array([item[1] for item in projected])
                    ordered[0] = [
                        np.percentile(top_values, 2),
                        y_top,
                    ]
                    ordered[3] = [
                        np.percentile(bottom_values, 2),
                        y_bottom,
                    ]
                    ordered[1] = [
                        np.percentile(top_values, 98),
                        y_top,
                    ]
                    ordered[2] = [
                        np.percentile(bottom_values, 98),
                        y_bottom,
                    ]

        bottom_line = _fit_keyboard_bottom(gray, best_bounds)
        if bottom_line is not None:
            slope, intercept = bottom_line
            ordered[3, 1] = slope * ordered[3, 0] + intercept
            ordered[2, 1] = slope * ordered[2, 0] + intercept
        return ordered

    # A product photo may have white keys connected to a pure-white backdrop.
    # In that case locate the long dark instrument body, then find the bright
    # key rows within its lower portion.
    dark_mask = cv2.inRange(gray, 0, 115)
    dark_mask = cv2.morphologyEx(
        dark_mask,
        cv2.MORPH_CLOSE,
        np.ones((3, close_width), dtype=np.uint8),
    )
    dark_contours, _ = cv2.findContours(
        dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    dark_candidates = []
    for contour in dark_contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if (
            box_height > 0
            and box_width / box_height >= 4.0
            and box_width >= width * 0.45
            and height * 0.05 <= box_height <= height * 0.4
        ):
            dark_candidates.append((box_width * box_height, x, y, box_width, box_height))
    if not dark_candidates:
        if allow_rotation:
            angle = _dominant_rotation(gray)
            if angle is not None:
                rotated, rotation_matrix = _rotate_expanded(frame, angle)
                rotated_points = detect_keyboard_corners(
                    rotated, allow_rotation=False
                )
                if rotated_points is not None:
                    inverse = cv2.invertAffineTransform(rotation_matrix)
                    homogeneous = np.column_stack(
                        [rotated_points, np.ones(4, dtype=np.float32)]
                    )
                    source_points = homogeneous @ inverse.T
                    return source_points.astype(np.float32)
        return None

    _area, x, y, box_width, box_height = max(dark_candidates)
    inset = max(2, int(box_width * 0.02))
    inner = gray[y : y + box_height, x + inset : x + box_width - inset]
    bright_rows = (inner > 150).mean(axis=1) >= 0.42
    changes = np.diff(
        np.pad(bright_rows, (1, 1), constant_values=False).astype(int)
    )
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0] - 1
    if len(starts) == 0:
        return None
    run_index = int(np.argmax(ends - starts))
    top = y + int(starts[run_index])
    bottom = y + int(ends[run_index])
    left = x + inset
    right = x + box_width - inset - 1
    return order_quad(
        np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
    )


def select_keyboard_corners(frame: np.ndarray) -> np.ndarray | None:
    """Let the user click the four keyboard corners in any order."""
    window = "Calibration - click 4 keyboard corners"
    points: list[tuple[int, int]] = []

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    while True:
        preview = frame.copy()
        for index, point in enumerate(points):
            cv2.circle(preview, point, 7, (0, 255, 255), -1)
            cv2.putText(
                preview,
                str(index + 1),
                (point[0] + 9, point[1] - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
        cv2.putText(
            preview,
            "Click 4 corners | R: reset | Enter: accept | Esc: cancel",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )
        cv2.imshow(window, preview)
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("r"), ord("R")):
            points.clear()
        elif key in (10, 13) and len(points) == 4:
            cv2.destroyWindow(window)
            return order_quad(np.array(points, dtype=np.float32))
        elif key == 27:
            cv2.destroyWindow(window)
            return None


class PianoKeyTracker:
    def __init__(
        self,
        white_key_count: int = 52,
        first_note: str = "A0",
        history_size: int = 7,
        prefer_observed_runs: bool = False,
        boundary_refinement_strength: float = 0.30,
        boundary_max_shift_ratio: float = 0.14,
        black_center_max_shift_ratio: float = 0.20,
    ):
        if white_key_count < 2:
            raise ValueError("white_key_count must be at least 2")
        self.white_key_count = white_key_count
        self.notes = make_white_note_names(first_note, white_key_count)
        self.history: deque[np.ndarray] = deque(maxlen=history_size)
        self.prefer_observed_runs = prefer_observed_runs
        self.boundary_refinement_strength = float(
            np.clip(boundary_refinement_strength, 0.0, 1.0)
        )
        self.boundary_max_shift_ratio = float(
            np.clip(boundary_max_shift_ratio, 0.02, 0.40)
        )
        self.black_center_max_shift_ratio = float(
            np.clip(black_center_max_shift_ratio, 0.0, 0.65)
        )
        self.last_boundary_fit_error = 1.0
        self.last_black_fit_error = 1.0

    @staticmethod
    def _boundary_signal(gray: np.ndarray) -> np.ndarray:
        height, width = gray.shape
        # The lower part has white-key separators without black-key interference.
        # Use only the lower white-key area. Including the black-key tips can
        # pull a white boundary toward a nearby black-key edge, especially in
        # strongly shadowed camera images.
        band = gray[int(height * 0.72) : int(height * 0.94)]
        band = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4)).apply(band)
        gradient = np.abs(cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3))
        # A true white-key seam remains an edge through most of the lower key
        # height. Reflections are often strong but short, so reward vertical
        # continuity in addition to raw mean edge strength.
        signal = gradient.mean(axis=0) + 0.8 * np.percentile(
            gradient, 35, axis=0
        )
        kernel = max(3, (width // 500) * 2 + 1)
        return cv2.GaussianBlur(signal.reshape(1, -1), (kernel, 1), 0).ravel()

    def _keyboard_span(self, gray: np.ndarray) -> tuple[int, int]:
        """Locate the left/right ends of the white-key bed."""
        height, width = gray.shape
        band = gray[int(height * 0.56) : int(height * 0.76)]
        brightness = band.mean(axis=0).astype(np.float32)
        expected_key_width = width / self.white_key_count
        blur_size = max(3, int(expected_key_width * 0.8) | 1)
        brightness = cv2.GaussianBlur(
            brightness.reshape(1, -1), (blur_size, 1), 0
        ).ravel()
        threshold, mask = cv2.threshold(
            brightness.astype(np.uint8),
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        del threshold
        mask = mask.ravel()

        # Use the longest bright run; side panels and the piano body are dark.
        changes = np.diff(np.pad(mask > 0, (1, 1), constant_values=False).astype(int))
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0] - 1
        if len(starts) == 0:
            return 0, width - 1
        lengths = ends - starts + 1
        index = int(np.argmax(lengths))
        left, right = int(starts[index]), int(ends[index])
        if right - left < width * 0.65:
            return 0, width - 1
        return left, right

    def detect_boundaries(self, keyboard: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(keyboard, cv2.COLOR_BGR2GRAY)
        width = gray.shape[1]
        signal = self._boundary_signal(gray)
        keyboard_left, keyboard_right = self._keyboard_span(gray)
        nominal = np.linspace(
            keyboard_left, keyboard_right, self.white_key_count + 1
        )
        spacing = (keyboard_right - keyboard_left) / self.white_key_count
        search_radius = max(2, int(spacing * self.boundary_max_shift_ratio))
        observed_shifts = np.zeros_like(nominal, dtype=np.float64)

        for index in range(1, self.white_key_count):
            center = int(round(nominal[index]))
            left = max(1, center - search_radius)
            right = min(width - 1, center + search_radius + 1)
            if right > left:
                observed = left + int(np.argmax(signal[left:right]))
                measured_shift = float(np.clip(
                    observed - nominal[index],
                    -spacing * self.boundary_max_shift_ratio,
                    spacing * self.boundary_max_shift_ratio,
                ))
                observed_shifts[index] = measured_shift

        # Lens distortion and a slightly imperfect outer quadrilateral create
        # a smooth, systematic drift across all 52 keys. Fitting one global
        # cubic curve follows that drift without allowing a reflection or hand
        # shadow to move an individual seam independently.
        normalized_positions = np.linspace(-1.0, 1.0, len(nominal))
        fit_weights = np.ones(len(nominal), dtype=np.float64)
        fit_weights[0] = fit_weights[-1] = 10.0
        coefficients = np.polyfit(
            normalized_positions,
            observed_shifts,
            3,
            w=fit_weights,
        )
        smooth_shifts = np.polyval(coefficients, normalized_positions)
        # The detected keyboard endpoints are authoritative.
        endpoint_trend = np.linspace(
            smooth_shifts[0], smooth_shifts[-1], len(smooth_shifts)
        )
        smooth_shifts -= endpoint_trend
        smooth_shifts = np.clip(
            smooth_shifts,
            -spacing * self.boundary_max_shift_ratio,
            spacing * self.boundary_max_shift_ratio,
        )
        refined = (
            nominal
            + smooth_shifts * self.boundary_refinement_strength
        )
        self.last_boundary_fit_error = float(
            np.median(np.abs(
                observed_shifts[1:-1] - smooth_shifts[1:-1]
            )) / max(spacing, 1e-6)
        )

        # Reject accidental duplicate/crossed peaks and retain regular spacing.
        minimum_gap = spacing * 0.45
        for index in range(1, len(refined) - 1):
            lower = refined[index - 1] + minimum_gap
            upper = nominal[index] + spacing * 0.38
            refined[index] = np.clip(refined[index], lower, upper)
        refined[0] = keyboard_left
        refined[-1] = keyboard_right

        # Use the same monotonic 53-boundary optimisation for both horizontal
        # and oblique videos. It follows real lower white-key seams while its
        # spacing constraints prevent shadows from changing sequence phase.
        if True:
            # Select the complete seam sequence globally. Every selected
            # boundary must have image-edge support, while the transition
            # constraint prevents one missing seam from creating a 40 px key
            # and a later duplicate from creating a half-width key.
            normalized_signal = signal.astype(np.float64)
            signal_range = float(np.ptp(normalized_signal))
            if signal_range > 1e-6:
                normalized_signal = (
                    normalized_signal - normalized_signal.min()
                ) / signal_range
                minimum_width = max(3, int(np.floor(spacing * 0.62)))
                maximum_width = max(
                    minimum_width + 1, int(np.ceil(spacing * 1.42))
                )
                negative_infinity = -1e12
                scores = np.full(width, negative_infinity, dtype=np.float64)
                scores[keyboard_left] = 0.0
                predecessors = np.zeros(
                    (self.white_key_count, width), dtype=np.int16
                )
                for step in range(1, self.white_key_count):
                    next_scores = np.full(
                        width, negative_infinity, dtype=np.float64
                    )
                    best_gaps = np.zeros(width, dtype=np.int16)
                    for gap in range(minimum_width, maximum_width + 1):
                        transition = scores[:-gap] - 0.018 * (
                            gap - spacing
                        ) ** 2
                        candidate = np.full(
                            width, negative_infinity, dtype=np.float64
                        )
                        candidate[gap:] = transition
                        better = candidate > next_scores
                        next_scores[better] = candidate[better]
                        best_gaps[better] = gap
                    next_scores += normalized_signal * 4.0
                    scores = next_scores
                    predecessors[step] = best_gaps

                best_penultimate = -1
                best_final_score = negative_infinity
                for gap in range(minimum_width, maximum_width + 1):
                    position = keyboard_right - gap
                    if position < 0 or position >= width:
                        continue
                    final_score = scores[position] - 0.018 * (
                        gap - spacing
                    ) ** 2
                    if final_score > best_final_score:
                        best_final_score = final_score
                        best_penultimate = position
                if best_penultimate >= 0:
                    sequence = np.empty(
                        self.white_key_count + 1, dtype=np.float64
                    )
                    sequence[-1] = keyboard_right
                    position = best_penultimate
                    for step in range(self.white_key_count - 1, 0, -1):
                        sequence[step] = position
                        position -= int(predecessors[step, position])
                    sequence[0] = keyboard_left
                    refined = sequence

        # Dark end cheeks and frame cropping make the brightness-derived outer
        # span less reliable than interior seams. Preserve every interior
        # boundary and extrapolate only A0's left edge and C8's right edge from
        # the median of five neighbouring, already validated white-key widths.
        if len(refined) >= 8:
            interior_widths = np.diff(refined)
            left_width = float(np.median(interior_widths[1:6]))
            right_width = float(np.median(interior_widths[-6:-1]))
            if spacing * 0.70 <= left_width <= spacing * 1.30:
                refined[0] = max(0.0, refined[1] - left_width)
            if spacing * 0.70 <= right_width <= spacing * 1.30:
                refined[-1] = min(width - 1.0, refined[-2] + right_width)

        # Confidence must describe the final selected boundaries, not the
        # discarded cubic proposal that preceded the global optimisation.
        observed_positions = nominal + observed_shifts
        self.last_boundary_fit_error = float(
            np.median(np.abs(
                observed_positions[1:-1] - refined[1:-1]
            )) / max(spacing, 1e-6)
        )

        self.history.append(refined)
        return np.median(np.stack(tuple(self.history)), axis=0)

    def detect_black_keys(
        self, keyboard: np.ndarray, boundaries: np.ndarray
    ) -> list[tuple[int, int, int, int]]:
        self.last_black_fit_error = 1.0
        height, width = keyboard.shape[:2]
        gray = cv2.cvtColor(keyboard, cv2.COLOR_BGR2GRAY)
        locally_normalized = cv2.createCLAHE(
            clipLimit=2.2, tileGridSize=(12, 4)
        ).apply(gray)
        average_white_width = (
            float(boundaries[-1] - boundaries[0]) / self.white_key_count
        )
        uniform_black_key_width = max(3, int(round(average_white_width * 0.68)))
        if uniform_black_key_width % 2 == 0:
            uniform_black_key_width += 1
        result = []

        # Prefer globally observed black-key runs. This also registers the
        # special single A#0 at the left end when an oblique crop contains a
        # small side margin.
        probe_top = int(height * 0.28)
        probe_bottom = int(height * 0.46)
        global_profile = locally_normalized[
            probe_top:probe_bottom
        ].mean(axis=0)
        global_threshold, _ = cv2.threshold(
            global_profile.astype(np.uint8).reshape(-1, 1),
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        global_dark = (global_profile <= min(float(global_threshold), 150.0)).astype(
            np.uint8
        )
        morphology_width = max(3, int(average_white_width * 0.12) | 1)
        global_dark = cv2.morphologyEx(
            global_dark.reshape(1, -1),
            cv2.MORPH_CLOSE,
            np.ones((1, morphology_width), dtype=np.uint8),
        ).ravel()
        changes = np.diff(
            np.pad(global_dark > 0, (1, 1), constant_values=False).astype(int)
        )
        run_starts = np.where(changes == 1)[0]
        run_ends = np.where(changes == -1)[0] - 1
        observed_runs = []
        for start, end in zip(run_starts, run_ends):
            run_width = end - start + 1
            if 0.25 * average_white_width <= run_width <= average_white_width:
                observed_runs.append(
                    (
                        float(global_profile[start : end + 1].mean()),
                        (start + end) / 2.0,
                    )
                )
        # Keep every plausible run and associate it with the nearest expected
        # musical position below. Selecting the 36 darkest runs directly can
        # admit a dark keyboard side panel and shift every following key.
        observed_centers = sorted(center for _score, center in observed_runs)
        direct_observed_centers: list[float] = []
        if self.prefer_observed_runs and len(observed_centers) >= 36:
            # In an oblique view the visible lower white-key seams can have a
            # one-key phase offset from the upper black-key row. When all 36
            # physical black runs are visible, trust their ordered geometry
            # directly. If extra side-panel runs exist, choose the consecutive
            # 36-run window without an abnormally large internal gap.
            best_score = float("inf")
            for start_index in range(len(observed_centers) - 36 + 1):
                candidate = observed_centers[start_index : start_index + 36]
                gaps = np.diff(candidate)
                typical_gap = float(np.median(gaps))
                score = float(
                    np.max(gaps) + np.mean(np.abs(gaps - typical_gap))
                )
                if score < best_score:
                    best_score = score
                    direct_observed_centers = candidate
        notes_with_black_key_to_right = {"A", "C", "D", "F", "G"}
        expected_black_centers = [
            float(boundaries[boundary_index])
            for boundary_index in range(1, len(boundaries) - 1)
            if self.notes[boundary_index - 1][0]
            in notes_with_black_key_to_right
        ]
        expected_black_classes = [
            self.notes[boundary_index - 1][0]
            for boundary_index in range(1, len(boundaries) - 1)
            if self.notes[boundary_index - 1][0]
            in notes_with_black_key_to_right
        ]
        global_black_centers: list[float] = []
        if len(observed_centers) >= 24:
            # Match physical dark runs to the 36 musical positions, then fit
            # one smooth camera/lens offset curve. Individual reflections are
            # rejected and cannot shift only one black-key outline.
            match_candidates = []
            for expected_index, expected_center in enumerate(
                expected_black_centers
            ):
                for observed_index, observed_center in enumerate(
                    observed_centers
                ):
                    distance = abs(observed_center - expected_center)
                    if distance <= average_white_width * 0.48:
                        match_candidates.append(
                            (distance, expected_index, observed_index)
                        )
            used_expected: set[int] = set()
            used_observed: set[int] = set()
            matched = []
            for distance, expected_index, observed_index in sorted(
                match_candidates
            ):
                if (
                    expected_index in used_expected
                    or observed_index in used_observed
                ):
                    continue
                used_expected.add(expected_index)
                used_observed.add(observed_index)
                matched.append((
                    expected_index,
                    observed_centers[observed_index]
                    - expected_black_centers[expected_index],
                ))
            if len(matched) >= 20:
                matched.sort()
                indices = np.asarray([item[0] for item in matched], dtype=np.float64)
                offsets = np.asarray([item[1] for item in matched], dtype=np.float64)
                def black_offset_design(model_indices: np.ndarray) -> np.ndarray:
                    normalized = (
                        model_indices
                        / max(1.0, len(expected_black_centers) - 1.0)
                        * 2.0 - 1.0
                    )
                    classes = [
                        expected_black_classes[int(round(index))]
                        for index in model_indices
                    ]
                    return np.column_stack([
                        np.ones(len(model_indices), dtype=np.float64),
                        normalized,
                        normalized ** 2,
                        normalized ** 3,
                        *[
                            np.asarray(
                                [key_class == name for key_class in classes],
                                dtype=np.float64,
                            )
                            for name in ("C", "D", "F", "G")
                        ],
                    ])

                design = black_offset_design(indices)
                coefficients = np.linalg.lstsq(
                    design, offsets, rcond=None
                )[0]
                residuals = np.abs(offsets - design @ coefficients)
                residual_limit = max(
                    1.5,
                    float(np.median(residuals)) * 3.0,
                )
                reliable = residuals <= residual_limit
                if int(np.count_nonzero(reliable)) >= 16:
                    coefficients = np.linalg.lstsq(
                        design[reliable], offsets[reliable], rcond=None
                    )[0]
                final_residuals = np.abs(
                    offsets - design @ coefficients
                )
                self.last_black_fit_error = float(
                    np.median(final_residuals)
                    / max(average_white_width, 1e-6)
                )
                all_indices = np.arange(
                    len(expected_black_centers), dtype=np.float64
                )
                fitted_offsets = (
                    black_offset_design(all_indices) @ coefficients
                )
                maximum_model_offset = (
                    average_white_width * self.black_center_max_shift_ratio
                )
                fitted_offsets = np.clip(
                    fitted_offsets,
                    -maximum_model_offset,
                    maximum_model_offset,
                )
                global_black_centers = [
                    float(center + offset)
                    for center, offset in zip(
                        expected_black_centers, fitted_offsets
                    )
                ]
                # On an 88-key piano indices 19 and 20 are the circled G#4 and
                # A#4. Their physical runs are clear in the opening no-hand
                # frames, so use those centres directly with a safety cap.
                # Every other black key retains the robust global/class model.
                for matched_position, (expected_index, measured_offset) in enumerate(matched):
                    if expected_index in (19, 20) and reliable[matched_position]:
                        measured_center = (
                            expected_black_centers[expected_index]
                            + float(measured_offset)
                        )
                        correction = float(np.clip(
                            (measured_center - global_black_centers[expected_index]),
                            -4.0,
                            4.0,
                        ))
                        global_black_centers[expected_index] += correction
        partial_observed_centers: list[float] = []
        if (
            self.prefer_observed_runs
            and not direct_observed_centers
            and len(observed_centers) >= 10
        ):
            # Match the black runs that survive glare to the nearest musical
            # seam, then interpolate their small physical left/right offsets
            # for keys whose dark interior has disappeared.
            expected_array = np.asarray(
                expected_black_centers, dtype=np.float64
            )
            observed_array = np.asarray(
                observed_centers, dtype=np.float64
            )
            best_global_offset = 0.0
            best_global_score = float("inf")
            for global_offset in np.linspace(
                -average_white_width * 0.9,
                average_white_width * 0.9,
                97,
            ):
                shifted_expected = expected_array + global_offset
                nearest_distances = np.asarray(
                    [
                        np.min(np.abs(shifted_expected - observed_center))
                        for observed_center in observed_array
                    ]
                )
                keep_count = max(
                    8, int(round(len(nearest_distances) * 0.84))
                )
                score = float(
                    np.mean(np.sort(nearest_distances)[:keep_count])
                )
                if score < best_global_score:
                    best_global_score = score
                    best_global_offset = float(global_offset)

            shifted_expected = expected_array + best_global_offset
            match_candidates = []
            for observed_index, observed_center in enumerate(observed_centers):
                distances = np.abs(shifted_expected - observed_center)
                expected_index = int(np.argmin(distances))
                distance = float(distances[expected_index])
                if distance <= average_white_width * 0.38:
                    match_candidates.append(
                        (distance, expected_index, observed_index)
                    )
            matched_expected: set[int] = set()
            matched_observed: set[int] = set()
            matched_pairs = []
            for distance, expected_index, observed_index in sorted(
                match_candidates
            ):
                if (
                    expected_index in matched_expected
                    or observed_index in matched_observed
                ):
                    continue
                matched_expected.add(expected_index)
                matched_observed.add(observed_index)
                matched_pairs.append(
                    (
                        expected_index,
                        observed_centers[observed_index]
                        - expected_black_centers[expected_index],
                    )
                )
            if len(matched_pairs) >= 10:
                matched_pairs.sort()
                matched_indices = np.asarray(
                    [index for index, _offset in matched_pairs],
                    dtype=np.float64,
                )
                matched_offsets = np.asarray(
                    [offset for _index, offset in matched_pairs],
                    dtype=np.float64,
                )
                median_offset = float(np.median(matched_offsets))
                mad = float(
                    np.median(np.abs(matched_offsets - median_offset))
                )
                reliable = (
                    np.abs(matched_offsets - median_offset)
                    <= max(3.0, mad * 3.0)
                )
                if int(np.count_nonzero(reliable)) >= 8:
                    all_indices = np.arange(
                        len(expected_black_centers), dtype=np.float64
                    )
                    interpolated_offsets = np.interp(
                        all_indices,
                        matched_indices[reliable],
                        matched_offsets[reliable],
                    )
                    partial_observed_centers = [
                        center + offset
                        for center, offset in zip(
                            expected_black_centers, interpolated_offsets
                        )
                    ]
        used_observed_centers: set[int] = set()

        # On a standard piano, a black key follows A, C, D, F and G, but not
        # B or E. Using the known musical layout prevents the dark side panels
        # and shadows from being mistaken for keys.
        accepted_center_offsets: list[float] = []
        black_key_ordinal = 0
        for boundary_index in range(1, len(boundaries) - 1):
            left_white_note = self.notes[boundary_index - 1][0]
            if left_white_note not in notes_with_black_key_to_right:
                continue
            nominal_center = float(boundaries[boundary_index])

            # Locate the actual dark key near its expected musical position.
            # Real black keys may sit slightly left or right of the white-key
            # seam, so their centre comes from the image with a bounded shift.
            direct_center = bool(
                global_black_centers
                or direct_observed_centers
                or partial_observed_centers
            )
            maximum_offset = (
                average_white_width * self.black_center_max_shift_ratio
            )
            nearby_observed = [
                (abs(observed_center - nominal_center), observed_index)
                for observed_index, observed_center in enumerate(observed_centers)
                if observed_index not in used_observed_centers
                and abs(observed_center - nominal_center) <= maximum_offset
            ]
            if global_black_centers:
                center = global_black_centers[black_key_ordinal]
            elif direct_center:
                source_centers = (
                    direct_observed_centers
                    if direct_observed_centers
                    else partial_observed_centers
                )
                center = source_centers[black_key_ordinal]
            elif nearby_observed:
                _, observed_index = min(nearby_observed)
                used_observed_centers.add(observed_index)
                center = observed_centers[observed_index]
            else:
                search_radius = max(3, int(average_white_width * 0.72))
                search_left = max(0, int(round(nominal_center)) - search_radius)
                search_right = min(
                    width, int(round(nominal_center)) + search_radius + 1
                )
                x_profile = locally_normalized[
                    probe_top:probe_bottom, search_left:search_right
                ].mean(axis=0)
                light_reference = float(np.percentile(x_profile, 85))
                darkness = np.clip(light_reference - x_profile, 0.0, None)
                darkness[darkness < np.max(darkness) * 0.18] = 0.0
                if float(darkness.sum()) > 0:
                    local_positions = np.arange(
                        len(x_profile), dtype=np.float32
                    )
                    measured_center = search_left + float(
                        np.sum(local_positions * darkness) / darkness.sum()
                    )
                else:
                    measured_center = nominal_center
                center = float(
                    np.clip(
                        measured_center,
                        nominal_center - maximum_offset,
                        nominal_center + maximum_offset,
                    )
                )
            # Reflections inside these two central keys previously overrode
            # their correct measured centres during the gradient refinement.
            preserve_measured_central_pair = black_key_ordinal in (19, 20)
            black_key_ordinal += 1

            # All black keys on the rectified keyboard share one width.
            key_width = uniform_black_key_width

            # Refine with both physical side edges. Under strong side light a
            # black key can be almost as bright as a white key, so choosing
            # only the darkest full-width window drifts toward a neighbouring
            # shadow. Its two outline transitions remain visible, however.
            smooth_profile = cv2.GaussianBlur(
                global_profile.astype(np.float32).reshape(1, -1),
                (5, 1),
                0,
            ).ravel()
            profile_gradient = np.gradient(smooth_profile)
            refine_fraction = 0.18 if direct_center else 0.24
            refine_radius = max(2, int(average_white_width * refine_fraction))
            refine_left = max(
                key_width // 2,
                int(round(center)) - refine_radius,
            )
            refine_right = min(
                width - key_width // 2 - 1,
                int(round(center)) + refine_radius,
            )
            if refine_right > refine_left and not preserve_measured_central_pair:
                half_width = key_width // 2
                edge_band = max(1, int(round(key_width * 0.12)))
                outside_band = max(2, int(round(key_width * 0.22)))
                candidate_scores = []
                for candidate in range(refine_left, refine_right + 1):
                    left_edge = candidate - half_width
                    right_edge = candidate + half_width
                    left_slice = profile_gradient[
                        max(0, left_edge - edge_band) :
                        min(width, left_edge + edge_band + 1)
                    ]
                    right_slice = profile_gradient[
                        max(0, right_edge - edge_band) :
                        min(width, right_edge + edge_band + 1)
                    ]
                    inside = smooth_profile[left_edge + 2 : right_edge - 1]
                    outside = np.concatenate(
                        (
                            smooth_profile[
                                max(0, left_edge - outside_band) : left_edge
                            ],
                            smooth_profile[
                                right_edge + 1 :
                                min(width, right_edge + outside_band + 1)
                            ],
                        )
                    )
                    edge_score = -float(np.min(left_slice)) + float(
                        np.max(right_slice)
                    )
                    contrast_score = (
                        float(outside.mean() - inside.mean())
                        if outside.size and inside.size
                        else 0.0
                    )
                    # Interior brightness is only a weak tie-breaker. A side
                    # reflection can brighten half of a real black key and
                    # otherwise make the darker half look like a complete key.
                    candidate_scores.append(edge_score + 0.08 * contrast_score)
                center = float(refine_left + int(np.argmax(candidate_scores)))

            # Edge refinement must still respect the musical seam. This final
            # clamp prevents a reflection inside a neighbouring white key from
            # pulling an otherwise correct black-key box sideways.
            center = float(np.clip(
                center,
                nominal_center - maximum_offset,
                nominal_center + maximum_offset,
            ))

            # Reject a sudden offset jump caused by an internal reflection
            # edge. Use the recent local trend instead of forcing every black
            # key onto the white-key seam; genuine left/right offsets and
            # gradual perspective drift are therefore preserved.
            measured_offset = center - nominal_center
            if accepted_center_offsets and not direct_center:
                local_offset = float(
                    np.median(accepted_center_offsets[-8:])
                )
                maximum_offset_jump = average_white_width * 0.10
                if abs(measured_offset - local_offset) > maximum_offset_jump:
                    measured_offset = local_offset
                    center = nominal_center + measured_offset
            accepted_center_offsets.append(measured_offset)

            left = int(round(center)) - key_width // 2
            right = left + key_width - 1
            if left < 0:
                right -= left
                left = 0
            if right >= width:
                left -= right - width + 1
                right = width - 1

            # Measure the vertical dark run using only the detected key width.
            inset = max(0, int((right - left + 1) * 0.12))
            vertical_patch = gray[:, left + inset : right - inset + 1]
            if vertical_patch.size == 0:
                continue
            y_profile = vertical_patch.mean(axis=1)
            y_threshold, _ = cv2.threshold(
                y_profile.astype(np.uint8).reshape(-1, 1),
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU,
            )
            dark_y = y_profile <= min(float(y_threshold), 155.0)

            # Pick the longest dark run that begins in the upper third.
            changes = np.diff(
                np.pad(dark_y, (1, 1), constant_values=False).astype(int)
            )
            starts = np.where(changes == 1)[0]
            ends = np.where(changes == -1)[0] - 1
            candidates = [
                (start, end)
                for start, end in zip(starts, ends)
                if start <= height * 0.35 and end - start >= height * 0.18
            ]
            if candidates:
                top, bottom = max(candidates, key=lambda pair: pair[1] - pair[0])
            else:
                top, bottom = 0, int(height * 0.53)

            result.append((left, top, right - left + 1, bottom - top + 1))

        # Perspective rectification makes keys in the same row share one
        # vertical extent. Use the median so a bright reflection on an
        # individual black key cannot truncate only that key's box.
        if result and not self.prefer_observed_runs:
            common_top = int(round(np.median([y for _x, y, _w, _h in result])))
            common_bottom = int(
                round(np.median([y + h - 1 for _x, y, _w, h in result]))
            )
            result = [
                (x, common_top, w, common_bottom - common_top + 1)
                for x, _y, w, _h in result
            ]
        return result

    def annotate(self, keyboard: np.ndarray) -> tuple[np.ndarray, dict]:
        output = keyboard.copy()
        height, width = output.shape[:2]
        source_gray = cv2.cvtColor(keyboard, cv2.COLOR_BGR2GRAY)
        boundaries = self.detect_boundaries(output)
        black_keys = self.detect_black_keys(output, boundaries)

        upper_boundaries = boundaries.copy()
        boundary_slopes = np.zeros_like(boundaries, dtype=np.float64)
        # Perspective comes exclusively from the outer homography. Do not fit
        # a separate slope for every key: hands and reflections can otherwise
        # bend a valid keyboard into a false fan. The monotonic boundary search
        # in detect_boundaries remains enabled and supplies adaptive x-positions.
        enable_per_key_residual_slopes = False
        if self.prefer_observed_runs and enable_per_key_residual_slopes:
            # A strongly oblique image can retain a small perspective fan
            # after the outer quadrilateral is rectified. Detect each white
            # seam again near the top of the exposed white-key area so the
            # annotation follows the real slanted seam instead of forcing a
            # vertical line.
            gray = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
            upper_band = gray[int(height * 0.56) : int(height * 0.72)]
            upper_band = cv2.createCLAHE(
                clipLimit=2.0, tileGridSize=(8, 3)
            ).apply(upper_band)
            upper_gradient = np.abs(
                cv2.Sobel(upper_band, cv2.CV_32F, 1, 0, ksize=3)
            )
            upper_signal = upper_gradient.mean(axis=0) + 0.8 * np.percentile(
                upper_gradient, 35, axis=0
            )
            upper_signal = cv2.GaussianBlur(
                upper_signal.reshape(1, -1), (3, 1), 0
            ).ravel()
            spacing = float(boundaries[-1] - boundaries[0]) / self.white_key_count
            search_radius = max(3, int(spacing * 0.46))
            for index in range(1, len(boundaries) - 1):
                center = int(round(boundaries[index]))
                left = max(1, center - search_radius)
                right = min(width - 1, center + search_radius + 1)
                if right > left:
                    upper_boundaries[index] = left + int(
                        np.argmax(upper_signal[left:right])
                    )
            # Perspective displacement changes smoothly across the key bed.
            # Fit that trend and discard isolated shadow/reflection peaks.
            fit_indices = np.arange(1, len(boundaries) - 1)
            measured_offsets = (
                upper_boundaries[fit_indices] - boundaries[fit_indices]
            )
            coefficients = np.polyfit(
                boundaries[fit_indices], measured_offsets, 2
            )
            predicted_offsets = np.polyval(
                coefficients, boundaries[fit_indices]
            )
            residuals = np.abs(measured_offsets - predicted_offsets)
            reliable = residuals <= max(4.0, spacing * 0.24)
            if int(np.count_nonzero(reliable)) >= 12:
                coefficients = np.polyfit(
                    boundaries[fit_indices][reliable],
                    measured_offsets[reliable],
                    2,
                )
            upper_boundaries = boundaries + np.polyval(
                coefficients, boundaries
            )
            upper_reference_y = height * 0.64
            lower_reference_y = height * 0.83
            boundary_slopes = (
                boundaries - upper_boundaries
            ) / max(1.0, lower_reference_y - upper_reference_y)

        def local_key_bottom(sample_x: int, expected_bottom: int) -> int:
            sample_x = int(np.clip(sample_x, 2, width - 3))
            vertical_profile = source_gray[
                :, sample_x - 2 : sample_x + 3
            ].mean(axis=1).astype(np.float32)
            vertical_profile = cv2.GaussianBlur(
                vertical_profile.reshape(-1, 1), (1, 5), 0
            ).ravel()
            vertical_gradient = np.gradient(vertical_profile)
            radius = max(6, int(height * 0.09))
            search_top = max(int(height * 0.30), expected_bottom - radius)
            search_bottom = min(
                int(height * 0.75), expected_bottom + radius + 1
            )
            if search_bottom <= search_top:
                return expected_bottom
            return search_top + int(
                np.argmax(vertical_gradient[search_top:search_bottom])
            )

        def local_key_top(sample_x: int, expected_bottom: int) -> int:
            """Find the first sustained bright white-key run beside a key."""
            sample_x = int(np.clip(sample_x, 2, width - 3))
            vertical_profile = source_gray[
                :, sample_x - 2 : sample_x + 3
            ].mean(axis=1).astype(np.float32)
            vertical_profile = cv2.GaussianBlur(
                vertical_profile.reshape(-1, 1), (1, 5), 0
            ).ravel()
            search_bottom = min(
                int(height * 0.55), max(8, expected_bottom - 8)
            )
            if search_bottom <= 8:
                return 0
            low_reference = float(
                np.percentile(vertical_profile[:search_bottom], 15)
            )
            high_reference = float(
                np.percentile(vertical_profile[:search_bottom], 88)
            )
            threshold = max(
                125.0,
                low_reference + (high_reference - low_reference) * 0.48,
            )
            bright = vertical_profile[:search_bottom] >= threshold
            minimum_run = max(6, int(height * 0.035))
            run_length = 0
            for row, is_bright in enumerate(bright):
                run_length = run_length + 1 if is_bright else 0
                if run_length >= minimum_run:
                    return row - run_length + 1
            return 0

        def local_black_key_top(
            key_center: float,
            key_width: int,
            expected_bottom: int,
            key_slope: float,
            reference_y: float,
        ) -> int | None:
            """Find where a dark key separates from the equally dark rail."""
            inset = max(2, int(round(key_width * 0.25)))
            band = max(3, int(round(key_width * 0.35)))
            search_bottom = min(
                int(height * 0.70), expected_bottom + 10
            )
            if search_bottom < 12:
                return None
            contrast = np.zeros(search_bottom, dtype=np.float32)
            half_width = key_width / 2.0
            for row in range(search_bottom):
                shifted_center = (
                    key_center + (row - reference_y) * key_slope
                )
                key_left = int(round(shifted_center - half_width))
                key_right = key_left + key_width
                inside_left = max(0, key_left + inset)
                inside_right = min(width, key_right - inset)
                outside_left = source_gray[
                    row, max(0, key_left - band) : max(0, key_left)
                ]
                outside_right = source_gray[
                    row,
                    min(width, key_right) :
                    min(width, key_right + band),
                ]
                outside = np.concatenate(
                    [part for part in (outside_left, outside_right) if part.size]
                )
                if inside_right > inside_left and outside.size:
                    inside_mean = float(
                        source_gray[
                            row, inside_left:inside_right
                        ].mean()
                    )
                    contrast[row] = float(outside.mean()) - inside_mean
            threshold = max(
                10.0,
                float(np.percentile(contrast[:search_bottom], 70)) * 0.45,
            )
            separated = (
                contrast[:search_bottom] >= threshold
            ).astype(np.uint8)
            separated = cv2.morphologyEx(
                separated[:, None],
                cv2.MORPH_CLOSE,
                np.ones((5, 1), dtype=np.uint8),
            )[:, 0]
            changes = np.diff(
                np.r_[0, separated, 0].astype(np.int16)
            )
            runs = [
                (int(start), int(end))
                for start, end in zip(
                    np.flatnonzero(changes == 1),
                    np.flatnonzero(changes == -1),
                )
                if end - start >= 6
            ]
            if not runs:
                return None
            near_tip = [
                run
                for run in runs
                if run[1] >= expected_bottom - int(height * 0.07)
            ]
            selected = max(
                near_tip or runs, key=lambda run: run[1] - run[0]
            )
            return selected[0]

        top_edge_coefficients: np.ndarray | None = None
        if self.prefer_observed_runs:
            white_centers = (
                boundaries[:-1] + boundaries[1:]
            ) / 2.0
            top_samples = np.asarray(
                [
                    local_key_top(
                        int(round(sample_x)), int(height * 0.62)
                    )
                    for sample_x in white_centers
                ],
                dtype=np.float64,
            )
            reliable = (
                (top_samples >= 0)
                & (top_samples < height * 0.52)
            )
            if int(np.count_nonzero(reliable)) >= 12:
                sample_x = white_centers[reliable]
                sample_y = top_samples[reliable]
                coefficients = np.polyfit(sample_x, sample_y, 1)
                residuals = np.abs(
                    sample_y - np.polyval(coefficients, sample_x)
                )
                cutoff = max(
                    4.0, float(np.median(residuals)) * 3.0
                )
                inliers = residuals <= cutoff
                if int(np.count_nonzero(inliers)) >= 10:
                    coefficients = np.polyfit(
                        sample_x[inliers], sample_y[inliers], 1
                    )
                top_edge_coefficients = coefficients

        black_bottom_by_boundary = {}
        for black_x, black_y, black_width, black_height in black_keys:
            black_center = black_x + (black_width - 1) / 2.0
            boundary_index = int(np.argmin(np.abs(boundaries - black_center)))
            if self.prefer_observed_runs:
                expected_bottom = min(
                    height - 1, black_y + black_height - 1
                )
                bottom_shift = (
                    expected_bottom - height * 0.37
                ) * boundary_slopes[boundary_index]
                left_bottom_x = int(round(black_x + bottom_shift))
                right_bottom_x = int(
                    round(black_x + black_width - 1 + bottom_shift)
                )
                side_inset = max(3, int(round(black_width * 0.30)))
                left_bottom_y = local_key_bottom(
                    left_bottom_x + side_inset, expected_bottom
                )
                right_bottom_y = local_key_bottom(
                    right_bottom_x - side_inset, expected_bottom
                )
                # The white-key seam passes near the centre of the black key.
                # Start just below the slanted tip at that intersection.
                black_bottom_by_boundary[boundary_index] = (
                    int(round((left_bottom_y + right_bottom_y) / 2.0)) + 1
                )
            else:
                black_bottom_by_boundary[boundary_index] = (
                    black_y + black_height
                )

        white_key_polygons: list[dict[str, object]] = []
        polygon_reference_y = height * 0.83
        for key_index, note in enumerate(self.notes):
            left_slope = boundary_slopes[key_index]
            right_slope = boundary_slopes[key_index + 1]
            left_top_x = boundaries[key_index] + left_slope * (
                -polygon_reference_y
            )
            right_top_x = boundaries[key_index + 1] + right_slope * (
                -polygon_reference_y
            )
            left_bottom_x = boundaries[key_index] + left_slope * (
                (height - 1) - polygon_reference_y
            )
            right_bottom_x = boundaries[key_index + 1] + right_slope * (
                (height - 1) - polygon_reference_y
            )
            white_polygon = np.array(
                [
                    [int(round(left_top_x)), 0],
                    [int(round(right_top_x)), 0],
                    [int(round(right_bottom_x)), height - 1],
                    [int(round(left_bottom_x)), height - 1],
                ],
                dtype=np.int32,
            )
            white_polygon[:, 0] = np.clip(
                white_polygon[:, 0], 0, width - 1
            )
            white_key_polygons.append(
                {"note": note, "polygon": white_polygon}
            )

        for boundary_index, x in enumerate(boundaries):
            line_start = int(height * 0.53)
            if boundary_index in black_bottom_by_boundary:
                line_start = max(
                    line_start, black_bottom_by_boundary[boundary_index]
                )
            slope = boundary_slopes[boundary_index]
            lower_reference_y = height * 0.83
            start_x = x + slope * (line_start - lower_reference_y)
            bottom_x = x + slope * ((height - 1) - lower_reference_y)
            cv2.line(
                output,
                (
                    int(round(start_x)),
                    min(line_start, height - 1),
                ),
                (int(round(bottom_x)), height - 1),
                (0, 200, 255),
                1,
            )
        for index, note in enumerate(self.notes):
            center = int(round((boundaries[index] + boundaries[index + 1]) / 2))
            cv2.putText(
                output,
                note,
                (center - 11, height - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (20, 20, 220),
                1,
                cv2.LINE_AA,
            )
        corrected_black_tops: list[int] = []
        if self.prefer_observed_runs and black_keys:
            measured_black_tops: list[int] = []
            for key_x, key_y, key_width, key_height in black_keys:
                key_center = key_x + (key_width - 1) / 2.0
                key_boundary = int(
                    np.argmin(np.abs(boundaries - key_center))
                )
                key_reference_y = height * 0.37
                key_slope = boundary_slopes[key_boundary]
                key_bottom = min(
                    height - 1, key_y + key_height - 1
                )
                measured = local_black_key_top(
                    key_center,
                    key_width,
                    key_bottom,
                    key_slope,
                    key_reference_y,
                )
                if measured is None and top_edge_coefficients is not None:
                    measured = int(
                        round(
                            np.polyval(
                                top_edge_coefficients, key_center
                            )
                        )
                    )
                measured_black_tops.append(
                    int(key_y if measured is None else measured)
                )

            # Strong glare can erase only the upper part of one key and make
            # its detected top much lower than both neighbours.  Replace only
            # these downward outliers; retain real steps caused by the casing.
            for index, measured in enumerate(measured_black_tops):
                start = max(0, index - 2)
                end = min(len(measured_black_tops), index + 3)
                neighbours = (
                    measured_black_tops[start:index]
                    + measured_black_tops[index + 1 : end]
                )
                local_top = (
                    int(round(np.median(neighbours)))
                    if neighbours
                    else measured
                )
                maximum_drop = max(8, int(round(height * 0.055)))
                corrected_black_tops.append(
                    local_top
                    if measured > local_top + maximum_drop
                    else measured
                )

        black_key_polygons: list[dict[str, object]] = []
        for key_index, (x, y, w, h) in enumerate(black_keys):
            black_center = x + (w - 1) / 2.0
            boundary_index = int(
                np.argmin(np.abs(boundaries - black_center))
            )
            boundary_index = int(
                np.clip(boundary_index, 1, len(self.notes) - 1)
            )
            left_white_note = self.notes[boundary_index - 1]
            black_note = (
                f"{left_white_note[0]}#{left_white_note[1:]}"
            )
            if self.prefer_observed_runs:
                # The detected x centre comes from the upper black-key probe
                # band. Extend both side edges with the local white-seam
                # perspective slope so the blue outline follows a leaning key.
                line_reference_y = height * 0.37
                local_slope = boundary_slopes[boundary_index]
                expected_bottom = min(height - 1, y + h - 1)
                bottom_shift = (
                    expected_bottom - line_reference_y
                ) * local_slope
                left_bottom_x = int(round(x + bottom_shift))
                right_bottom_x = int(round(x + w - 1 + bottom_shift))

                # Sample just inside each side edge. The black-key tip can be
                # slanted in an oblique view, so its two sides need different
                # bottom y coordinates.
                side_inset = max(3, int(round(w * 0.30)))
                left_bottom_y = local_key_bottom(
                    left_bottom_x + side_inset, expected_bottom
                )
                right_bottom_y = local_key_bottom(
                    right_bottom_x - side_inset, expected_bottom
                )
                common_top_y = corrected_black_tops[key_index]
                common_top_y = int(
                    np.clip(common_top_y, 0, expected_bottom - 4)
                )
                left_top_y = common_top_y
                right_top_y = common_top_y
                left_top_shift = (
                    left_top_y - line_reference_y
                ) * local_slope
                right_top_shift = (
                    right_top_y - line_reference_y
                ) * local_slope
                polygon = np.array(
                    [
                        [int(round(x + left_top_shift)), left_top_y],
                        [
                            int(round(x + w - 1 + right_top_shift)),
                            right_top_y,
                        ],
                        [right_bottom_x, right_bottom_y],
                        [left_bottom_x, left_bottom_y],
                    ],
                    dtype=np.int32,
                )
                polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
                polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
                cv2.polylines(
                    output, [polygon], True, (255, 120, 0), 1, cv2.LINE_AA
                )
            else:
                polygon = np.array(
                    [
                        [x, y],
                        [x + w, y],
                        [x + w, y + h],
                        [x, y + h],
                    ],
                    dtype=np.int32,
                )
                polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
                polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
                cv2.rectangle(
                    output, (x, y), (x + w, y + h), (255, 120, 0), 1
                )
            black_key_polygons.append(
                {"note": black_note, "polygon": polygon}
            )

        return output, {
            "white_keys": self.white_key_count,
            "black_key_candidates": len(black_keys),
            "boundaries": boundaries,
            "white_key_polygons": white_key_polygons,
            "black_key_polygons": black_key_polygons,
            "boundary_fit_error": self.last_boundary_fit_error,
            "black_fit_error": self.last_black_fit_error,
        }


def find_key_at_keyboard_point(
    point: tuple[float, float],
    tracker_info: dict,
) -> dict[str, object] | None:
    """Return the black/white key containing a normalized keyboard point."""
    test_point = (float(point[0]), float(point[1]))
    for key in tracker_info.get("black_key_polygons", []):
        polygon = np.asarray(key["polygon"], dtype=np.float32)
        if cv2.pointPolygonTest(polygon, test_point, False) >= 0:
            return {
                "note": str(key["note"]),
                "key_type": "black",
                "polygon": key["polygon"],
            }
    for key in tracker_info.get("white_key_polygons", []):
        polygon = np.asarray(key["polygon"], dtype=np.float32)
        if cv2.pointPolygonTest(polygon, test_point, False) >= 0:
            return {
                "note": str(key["note"]),
                "key_type": "white",
                "polygon": key["polygon"],
            }
    return None


def find_note_at_keyboard_point(
    point: tuple[float, float],
    tracker_info: dict,
) -> str | None:
    """Return only the note name at a normalized keyboard point."""
    key = find_key_at_keyboard_point(point, tracker_info)
    return None if key is None else str(key["note"])


def normalize_keyboard_orientation(
    keyboard: np.ndarray,
    return_transform: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Place black keys at the top while preserving left-to-right note order."""
    gray = cv2.cvtColor(keyboard, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    transform = np.eye(3, dtype=np.float64)
    gradient_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    upper_edges = float(gradient_x[: int(height * 0.46)].mean())
    lower_edges = float(gradient_x[int(height * 0.54) :].mean())
    if lower_edges > upper_edges * 1.12:
        # A perspective warp can arrive rotated by 180 degrees. Flipping only
        # vertically puts black keys back on top but leaves A0 and C8 swapped.
        # Rotate both axes so black keys are on top and the musical direction
        # is preserved.
        keyboard = cv2.flip(keyboard, -1)
        gray = cv2.flip(gray, -1)
        transform = np.array(
            [
                [-1.0, 0.0, width - 1.0],
                [0.0, -1.0, height - 1.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ) @ transform

    # Remove any piano casing left above or below the keys after automatic
    # rotation/perspective correction.
    bright_fraction = (gray > 160).mean(axis=1)
    key_rows = bright_fraction >= 0.46
    changes = np.diff(
        np.pad(key_rows, (1, 1), constant_values=False).astype(int)
    )
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0] - 1
    if len(starts):
        index = int(np.argmax(ends - starts))
        bright_top = int(starts[index])
        bottom = int(ends[index])
        bright_height = bottom - bright_top + 1
        # The longest bright run may begin below the black-key tips. Use it
        # only to locate the white-key bottom, then extend upward far enough
        # to retain the full black-key section.
        top = max(0, bright_top - int(bright_height * 1.55))
        if bottom - top + 1 >= height * 0.35:
            cropped_height = bottom - top + 1
            keyboard = cv2.resize(
                keyboard[top : bottom + 1],
                (keyboard.shape[1], height),
                interpolation=cv2.INTER_CUBIC,
            )
            vertical_scale = (height - 1.0) / max(
                1.0, cropped_height - 1.0
            )
            crop_transform = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, vertical_scale, -top * vertical_scale],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            transform = crop_transform @ transform
    if return_transform:
        return keyboard, transform
    return keyboard


def normalize_keyboard_note_direction(
    keyboard: np.ndarray,
    return_transform: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Put the isolated A#0 end on the left for a full 88-key keyboard."""
    gray = cv2.cvtColor(keyboard, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    tracker = PianoKeyTracker()
    keyboard_left, keyboard_right = tracker._keyboard_span(gray)
    average_white_width = (keyboard_right - keyboard_left) / 52.0

    normalized = cv2.createCLAHE(
        clipLimit=2.2, tileGridSize=(12, 4)
    ).apply(gray)
    profile = normalized[
        int(height * 0.28) : int(height * 0.46)
    ].mean(axis=0)
    threshold, _ = cv2.threshold(
        profile.astype(np.uint8).reshape(-1, 1),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    dark = (profile <= min(float(threshold), 150.0)).astype(np.uint8)
    morphology_width = max(3, int(average_white_width * 0.12) | 1)
    dark = cv2.morphologyEx(
        dark.reshape(1, -1),
        cv2.MORPH_CLOSE,
        np.ones((1, morphology_width), dtype=np.uint8),
    ).ravel()
    changes = np.diff(
        np.pad(dark > 0, (1, 1), constant_values=False).astype(int)
    )
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0] - 1
    centers = sorted(
        (start + end) / 2.0
        for start, end in zip(starts, ends)
        if 0.25 * average_white_width
        <= end - start + 1
        <= average_white_width
    )
    if len(centers) < 36:
        # Glare may hide several black runs. The 180-degree normalization has
        # already preserved left/right direction, so insufficient evidence
        # must not trigger a speculative horizontal flip.
        if return_transform:
            return keyboard, np.eye(3, dtype=np.float64)
        return keyboard

    best_centers = centers[:36]
    best_score = float("inf")
    for start_index in range(len(centers) - 36 + 1):
        candidate = centers[start_index : start_index + 36]
        gaps = np.diff(candidate)
        typical_gap = float(np.median(gaps))
        score = float(np.max(gaps) + np.mean(np.abs(gaps - typical_gap)))
        if score < best_score:
            best_score = score
            best_centers = candidate

    left_margin = best_centers[0] - keyboard_left
    right_margin = keyboard_right - best_centers[-1]
    if left_margin > right_margin:
        keyboard = cv2.flip(keyboard, 1)
        transform = np.array(
            [
                [-1.0, 0.0, width - 1.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        if return_transform:
            return keyboard, transform
        return keyboard
    if return_transform:
        return keyboard, np.eye(3, dtype=np.float64)
    return keyboard


def project_keyboard_annotations_to_original(
    original: np.ndarray,
    keyboard: np.ndarray,
    annotated_keyboard: np.ndarray,
    original_to_keyboard: np.ndarray,
) -> np.ndarray:
    """Project only drawn annotation pixels back onto the source frame."""
    if keyboard.shape != annotated_keyboard.shape:
        raise ValueError("Keyboard and annotated image sizes must match")
    difference = cv2.absdiff(annotated_keyboard, keyboard)
    annotation_mask = (
        np.max(difference, axis=2) >= 18
    ).astype(np.uint8) * 255
    annotation_mask = cv2.dilate(
        annotation_mask, np.ones((3, 3), dtype=np.uint8)
    )
    inverse = np.linalg.inv(
        np.asarray(original_to_keyboard, dtype=np.float64)
    )
    height, width = original.shape[:2]
    projected_annotations = cv2.warpPerspective(
        annotated_keyboard,
        inverse,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    projected_mask = cv2.warpPerspective(
        annotation_mask,
        inverse,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
    )
    result = original.copy()
    active = projected_mask > 0
    result[active] = projected_annotations[active]
    return result


def build_keyboard_annotation_layer(
    frame_shape: tuple[int, ...],
    keyboard: np.ndarray,
    annotated_keyboard: np.ndarray,
    original_to_keyboard: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a reusable annotation-only layer for subsequent video frames."""
    difference = cv2.absdiff(annotated_keyboard, keyboard)
    annotation_mask = (np.max(difference, axis=2) >= 18).astype(np.uint8) * 255
    annotation_mask = cv2.dilate(
        annotation_mask, np.ones((3, 3), dtype=np.uint8)
    )
    inverse = np.linalg.inv(np.asarray(original_to_keyboard, dtype=np.float64))
    height, width = frame_shape[:2]
    layer = cv2.warpPerspective(
        annotated_keyboard, inverse, (width, height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
    )
    mask = cv2.warpPerspective(
        annotation_mask, inverse, (width, height),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
    ) > 0
    return layer, mask


def original_point_to_keyboard(
    point: tuple[float, float],
    original_to_keyboard: np.ndarray,
) -> tuple[float, float]:
    """Map one camera-frame point into normalized keyboard coordinates."""
    source = np.asarray([[point]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(
        source, np.asarray(original_to_keyboard, dtype=np.float64)
    )[0, 0]
    return float(mapped[0]), float(mapped[1])


def keyboard_point_to_original(
    point: tuple[float, float],
    original_to_keyboard: np.ndarray,
) -> tuple[float, float]:
    """Map one normalized keyboard point back into camera-frame coordinates."""
    source = np.asarray([[point]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(
        source,
        np.linalg.inv(
            np.asarray(original_to_keyboard, dtype=np.float64)
        ),
    )[0, 0]
    return float(mapped[0]), float(mapped[1])


class KeyboardCornerTracker:
    """Track a detected keyboard quadrilateral without a learned model."""

    def __init__(
        self,
        minimum_points: int = 18,
        minimum_inlier_ratio: float = 0.55,
        smoothing: float = 0.72,
    ):
        self.minimum_points = minimum_points
        self.minimum_inlier_ratio = minimum_inlier_ratio
        self.smoothing = smoothing
        self.previous_gray: np.ndarray | None = None
        self.points: np.ndarray | None = None
        self.corners: np.ndarray | None = None
        self.frame_count = 0
        self.last_inlier_ratio = 0.0
        self.last_point_count = 0

    @staticmethod
    def _feature_mask(shape: tuple[int, int], corners: np.ndarray) -> np.ndarray:
        polygon_mask = np.zeros(shape, dtype=np.uint8)
        polygon = np.rint(corners).astype(np.int32)
        cv2.fillConvexPoly(polygon_mask, polygon, 255)
        # Track only the stable outer keyboard boundary. Filling the complete
        # key bed lets hands become newly refreshed optical-flow features and
        # can drag a stationary overlay during playing.
        edge_mask = cv2.Canny(polygon_mask, 50, 150)
        edge_mask = cv2.dilate(
            edge_mask, np.ones((25, 25), dtype=np.uint8), iterations=1
        )
        return edge_mask

    def _find_features(
        self, gray: np.ndarray, corners: np.ndarray
    ) -> np.ndarray | None:
        mask = self._feature_mask(gray.shape, corners)
        return cv2.goodFeaturesToTrack(
            gray,
            maxCorners=240,
            qualityLevel=0.008,
            minDistance=6,
            mask=mask,
            blockSize=7,
        )

    def initialize(self, frame: np.ndarray, corners: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners = np.asarray(corners, dtype=np.float32)
        points = self._find_features(gray, corners)
        if points is None or len(points) < self.minimum_points:
            return False
        self.previous_gray = gray
        self.points = points
        self.corners = corners.copy()
        self.frame_count = 0
        self.last_point_count = len(points)
        self.last_inlier_ratio = 1.0
        return True

    @staticmethod
    def _valid_corners(corners: np.ndarray, shape: tuple[int, int]) -> bool:
        height, width = shape
        if not np.isfinite(corners).all():
            return False
        area = abs(float(cv2.contourArea(corners.astype(np.float32))))
        frame_area = float(width * height)
        if not (frame_area * 0.015 <= area <= frame_area * 0.65):
            return False
        margin_x = width * 0.25
        margin_y = height * 0.25
        if (
            corners[:, 0].min() < -margin_x
            or corners[:, 0].max() > width + margin_x
            or corners[:, 1].min() < -margin_y
            or corners[:, 1].max() > height + margin_y
        ):
            return False
        edge_lengths = [
            np.linalg.norm(corners[(index + 1) % 4] - corners[index])
            for index in range(4)
        ]
        return min(edge_lengths) >= 12

    def update(self, frame: np.ndarray) -> tuple[np.ndarray | None, float]:
        if self.previous_gray is None or self.points is None or self.corners is None:
            return None, 0.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        next_points, status, errors = cv2.calcOpticalFlowPyrLK(
            self.previous_gray,
            gray,
            self.points,
            None,
            winSize=(25, 25),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        )
        if next_points is None or status is None:
            return None, 0.0
        status = status.ravel().astype(bool)
        if errors is not None:
            status &= errors.ravel() < 35
        previous_good = self.points.reshape(-1, 2)[status]
        next_good = next_points.reshape(-1, 2)[status]
        self.last_point_count = len(next_good)
        if len(next_good) < self.minimum_points:
            return None, 0.0

        homography, inlier_mask = cv2.findHomography(
            previous_good,
            next_good,
            cv2.RANSAC,
            3.0,
        )
        if homography is None or inlier_mask is None:
            return None, 0.0
        inliers = inlier_mask.ravel().astype(bool)
        inlier_ratio = float(inliers.mean())
        self.last_inlier_ratio = inlier_ratio
        if inlier_ratio < self.minimum_inlier_ratio:
            return None, inlier_ratio

        transformed = cv2.perspectiveTransform(
            self.corners.reshape(1, 4, 2), homography
        )[0]
        if not self._valid_corners(transformed, gray.shape):
            return None, inlier_ratio
        smoothed = (
            self.smoothing * transformed
            + (1.0 - self.smoothing) * self.corners
        ).astype(np.float32)

        self.previous_gray = gray
        self.corners = smoothed
        self.points = next_good[inliers].reshape(-1, 1, 2)
        self.frame_count += 1

        # Periodically refresh points inside the latest quadrilateral.
        if self.frame_count % 20 == 0 or len(self.points) < 45:
            refreshed = self._find_features(gray, self.corners)
            if refreshed is not None and len(refreshed) >= self.minimum_points:
                self.points = refreshed
        confidence = min(
            1.0,
            inlier_ratio
            * min(1.0, self.last_point_count / 60.0),
        )
        return self.corners.copy(), confidence


def parse_roi(value: str) -> tuple[int, int, int, int]:
    try:
        x, y, width, height = (int(part) for part in value.split(","))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("ROI 格式必須是 x,y,width,height") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("ROI 的寬和高必須大於 0")
    return x, y, width, height


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Real-time piano keyboard labelling")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--image", type=Path, help="Test one image instead of a camera")
    parser.add_argument("--video", type=Path, help="Analyse a video instead of a camera")
    parser.add_argument(
        "--input-dir",
        type=Path,
        nargs="?",
        const=INPUT_DIR,
        help="Analyse every supported video in a directory (default: input)",
    )
    parser.add_argument("--roi", type=parse_roi, help="Image test ROI: x,y,width,height")
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Skip automatic keyboard detection and click four corners",
    )
    parser.add_argument("--white-keys", type=int, default=52)
    parser.add_argument("--first-note", default="A0")
    parser.add_argument("--width", type=int, default=1560)
    parser.add_argument("--height", type=int, default=260)
    parser.add_argument("--output", type=Path, help="Save annotated image in --image mode")
    parser.add_argument("--output-video", type=Path, default=DEFAULT_OUTPUT_VIDEO)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="MediaPipe hand model")
    parser.add_argument("--analyze-every", type=int, default=DEFAULT_ANALYZE_EVERY, help="Run hand/key analysis every N frames")
    parser.add_argument("--analysis-fps", type=float, help="Override --analyze-every with analyses per second")
    parser.add_argument(
        "--keyboard-calibration-frames",
        type=int,
        default=KEYBOARD_CALIBRATION_FRAMES,
        help="Opening no-hand frames used once to lock the 88-key layout",
    )
    parser.add_argument(
        "--keyboard-brightness-threshold",
        type=int,
        default=KEYBOARD_BRIGHTNESS_THRESHOLD,
        help="Minimum grayscale value used to find the white-key bed",
    )
    parser.add_argument(
        "--keyboard-min-bright-fraction",
        type=float,
        default=KEYBOARD_MIN_BRIGHT_FRACTION,
        help="Minimum bright fraction of a row belonging to the key bed",
    )
    parser.add_argument(
        "--key-boundary-refinement",
        type=float,
        default=KEY_BOUNDARY_REFINEMENT,
        help="Blend of observed white-key seams (0=uniform, 1=fully observed)",
    )
    parser.add_argument(
        "--key-boundary-max-shift",
        type=float,
        default=KEY_BOUNDARY_MAX_SHIFT,
        help="Maximum white seam shift as a fraction of one white key",
    )
    parser.add_argument(
        "--black-key-max-shift",
        type=float,
        default=BLACK_KEY_MAX_SHIFT,
        help="Maximum black-key centre shift from its musical boundary",
    )
    parser.add_argument("--pressure", action="store_true", help="Require glove pressure for an active key result")
    parser.add_argument("--pressure-host", default=DEFAULT_PRESSURE_HOST)
    parser.add_argument("--pressure-port", type=int, default=DEFAULT_PRESSURE_PORT)
    parser.add_argument("--pressure-threshold", type=float, default=DEFAULT_PRESSURE_THRESHOLD)
    parser.add_argument("--pressure-baseline-samples", type=int, default=DEFAULT_PRESSURE_BASELINE_SAMPLES)
    parser.add_argument("--no-display", action="store_true", help="Do not open preview windows")
    return parser


def process_image(args) -> int:
    frame = read_image(args.image)
    if frame is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")
    original_frame = frame.copy()
    oblique_view = False
    if args.roi:
        x, y, width, height = args.roi
        frame = frame[y : y + height, x : x + width]
        keyboard = cv2.resize(
            frame, (args.width, args.height), interpolation=cv2.INTER_CUBIC
        )
        matrix = np.array(
            [
                [args.width / float(width), 0.0, -x * args.width / float(width)],
                [0.0, args.height / float(height), -y * args.height / float(height)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    else:
        points = detect_keyboard_corners(frame)
        if points is None:
            raise ValueError(
                "Cannot locate the keyboard automatically; provide --roi"
            )
        top_edge = points[1] - points[0]
        keyboard_angle = abs(
            float(np.degrees(np.arctan2(top_edge[1], top_edge[0])))
        )
        oblique_view = keyboard_angle >= 12.0
        warp_points = points
        trim_keyboard_sides = oblique_view
        left_depth = float(np.linalg.norm(points[3] - points[0]))
        right_depth = float(np.linalg.norm(points[2] - points[1]))
        depth_ratio = max(left_depth, right_depth) / max(
            1.0, min(left_depth, right_depth)
        )
        if oblique_view and depth_ratio >= 1.35:
            refined_points = refine_corners_to_white_key_bed(
                frame, points, enforce_parallel=False
            )
            if refined_points is not None:
                warp_points, geometry_details = (
                    optimize_keyboard_corners(
                        frame, refined_points, args.white_keys
                    )
                )
                print(
                    f"corner_depth_ratio={depth_ratio:.2f} "
                    "using_white_key_bed_refinement"
                )
                print(
                    "corner_geometry_score="
                    f"{geometry_details['score']:.3f} "
                    "seam_drift="
                    f"{geometry_details['seam_drift']:.3f} "
                    "width_variation="
                    f"{geometry_details['width_variation']:.3f} "
                    "left_shifts="
                    f"[{geometry_details['left_top_shift']:.2f}, "
                    f"{geometry_details['left_bottom_shift']:.2f}] "
                    "right_shifts="
                    f"[{geometry_details['right_top_shift']:.2f}, "
                    f"{geometry_details['right_bottom_shift']:.2f}]"
                )
        matrix = perspective_matrix(warp_points, args.width, args.height)
        keyboard = cv2.warpPerspective(
            frame, matrix, (args.width, args.height)
        )
        print(f"auto_corners={np.rint(warp_points).astype(int).tolist()}")
    keyboard, orientation_transform = normalize_keyboard_orientation(
        keyboard, return_transform=True
    )
    original_to_keyboard = (
        orientation_transform @ np.asarray(matrix, dtype=np.float64)
    )
    if oblique_view:
        keyboard, direction_transform = normalize_keyboard_note_direction(
            keyboard, return_transform=True
        )
        original_to_keyboard = (
            direction_transform @ original_to_keyboard
        )
    tracker = PianoKeyTracker(
        args.white_keys,
        args.first_note,
        prefer_observed_runs=oblique_view,
    )
    post_annotation_crop: tuple[int, int] | None = None
    if not args.roi and trim_keyboard_sides:
        keyboard_gray = cv2.cvtColor(keyboard, cv2.COLOR_BGR2GRAY)
        span_band = keyboard_gray[
            int(args.height * 0.56) : int(args.height * 0.84)
        ]
        span_profile = np.percentile(span_band, 70, axis=0)
        span_threshold = float(
            np.clip(np.median(span_profile) * 0.75, 155.0, 200.0)
        )
        bright_span = (span_profile >= span_threshold).astype(np.uint8)
        close_width = max(
            5, int(round(args.width / args.white_keys * 0.38)) | 1
        )
        bright_span = cv2.morphologyEx(
            bright_span[None, :],
            cv2.MORPH_CLOSE,
            np.ones((1, close_width), dtype=np.uint8),
        )[0]
        changes = np.diff(
            np.r_[0, bright_span, 0].astype(np.int16)
        )
        span_runs = [
            (int(end - start), int(start), int(end - 1))
            for start, end in zip(
                np.flatnonzero(changes == 1),
                np.flatnonzero(changes == -1),
            )
        ]
        if span_runs:
            _length, white_left, white_right = max(span_runs)
        else:
            white_left, white_right = 0, args.width - 1
        margin = max(2, int(round(args.width * 0.003)))
        crop_left = max(0, white_left - margin)
        crop_right = min(args.width - 1, white_right + margin)
        if (
            crop_right - crop_left >= args.width * 0.82
            and (crop_left > margin or crop_right < args.width - 1 - margin)
        ):
            post_annotation_crop = (crop_left, crop_right)
            print(
                f"white_key_horizontal_crop="
                f"[{crop_left}, {crop_right}]"
            )
    annotated, info = tracker.annotate(keyboard)
    original_annotated = project_keyboard_annotations_to_original(
        original_frame,
        keyboard,
        annotated,
        original_to_keyboard,
    )
    if post_annotation_crop is not None:
        crop_left, crop_right = post_annotation_crop
        annotated = cv2.resize(
            annotated[:, crop_left : crop_right + 1],
            (args.width, args.height),
            interpolation=cv2.INTER_CUBIC,
        )
    print(
        f"white_keys={info['white_keys']} "
        f"black_key_candidates={info['black_key_candidates']}"
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not write_image(args.output, annotated):
            raise OSError(f"Cannot save output: {args.output}")
        print(f"saved={args.output}")
        original_output = args.output.with_name(
            f"{args.output.stem}_original{args.output.suffix}"
        )
        if not write_image(original_output, original_annotated):
            raise OSError(
                f"Cannot save original-coordinate output: {original_output}"
            )
        print(f"saved_original={original_output}")
    else:
        cv2.imshow("Piano recognition", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def process_camera(args) -> int:
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open camera {args.camera}")
    ok, frame = capture.read()
    if not ok:
        capture.release()
        raise RuntimeError("Camera opened but did not return a frame")

    points = None if args.manual else detect_keyboard_corners(frame)
    if points is not None:
        print(f"auto_corners={np.rint(points).astype(int).tolist()}")
    else:
        print("Automatic keyboard detection failed; starting manual calibration")
        points = select_keyboard_corners(frame)
    if points is None:
        capture.release()
        return 1
    top_edge = points[1] - points[0]
    keyboard_angle = abs(
        float(np.degrees(np.arctan2(top_edge[1], top_edge[0])))
    )
    oblique_view = keyboard_angle >= 12.0
    left_depth = float(np.linalg.norm(points[3] - points[0]))
    right_depth = float(np.linalg.norm(points[2] - points[1]))
    depth_ratio = max(left_depth, right_depth) / max(
        1.0, min(left_depth, right_depth)
    )
    if oblique_view and depth_ratio >= 1.35:
        refined_points = refine_corners_to_white_key_bed(
            frame, points, enforce_parallel=False
        )
        if refined_points is not None:
            points, _ = optimize_keyboard_corners(
                frame, refined_points, args.white_keys
            )
            print(
                f"corner_depth_ratio={depth_ratio:.2f} "
                "using_white_key_bed_refinement"
            )
    matrix = perspective_matrix(points, args.width, args.height)
    key_tracker = PianoKeyTracker(
        args.white_keys,
        args.first_note,
        prefer_observed_runs=oblique_view,
    )
    corner_tracker = KeyboardCornerTracker()
    tracking_active = corner_tracker.initialize(frame, points)
    tracking_confidence = 1.0 if tracking_active else 0.0

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        tracking_status = "TRACK"
        if tracking_active:
            tracked_points, tracking_confidence = corner_tracker.update(frame)
            if tracked_points is not None:
                points = tracked_points
                matrix = perspective_matrix(points, args.width, args.height)
            else:
                tracking_active = False

        if not tracking_active:
            tracking_status = "RELOCALIZE"
            new_points = detect_keyboard_corners(frame)
            if new_points is not None:
                if oblique_view:
                    refined_points = refine_corners_to_white_key_bed(
                        frame, new_points
                    )
                    if refined_points is not None:
                        new_points = refined_points
                points = new_points
                matrix = perspective_matrix(points, args.width, args.height)
                tracking_active = corner_tracker.initialize(frame, points)
                tracking_confidence = 1.0 if tracking_active else 0.0
                key_tracker.history.clear()

        keyboard = cv2.warpPerspective(frame, matrix, (args.width, args.height))
        keyboard = normalize_keyboard_orientation(keyboard)
        if oblique_view:
            keyboard = normalize_keyboard_note_direction(keyboard)
        annotated, info = key_tracker.annotate(keyboard)
        status_color = (
            (40, 240, 40) if tracking_active else (20, 80, 255)
        )
        cv2.putText(
            annotated,
            (
                f"{tracking_status} confidence={tracking_confidence:.2f} "
                f"points={corner_tracker.last_point_count} "
                f"white={info['white_keys']} "
                f"black={info['black_key_candidates']}"
            ),
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            status_color,
            2,
        )
        cv2.imshow("Piano recognition | Q quit | A auto | C manual", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("c"), ord("C")):
            new_points = select_keyboard_corners(frame)
            if new_points is not None:
                points = new_points
                matrix = perspective_matrix(new_points, args.width, args.height)
                tracking_active = corner_tracker.initialize(frame, new_points)
                key_tracker.history.clear()
        if key in (ord("a"), ord("A")):
            new_points = detect_keyboard_corners(frame)
            if new_points is not None:
                if oblique_view:
                    refined_points = refine_corners_to_white_key_bed(
                        frame, new_points
                    )
                    if refined_points is not None:
                        new_points = refined_points
                points = new_points
                matrix = perspective_matrix(new_points, args.width, args.height)
                tracking_active = corner_tracker.initialize(frame, new_points)
                key_tracker.history.clear()

    capture.release()
    cv2.destroyAllWindows()
    return 0


def _detect_axis_aligned_key_bed(
    frame: np.ndarray,
    brightness_threshold: int,
    minimum_bright_fraction: float,
    verbose: bool = True,
) -> np.ndarray | None:
    """Find a tight fallback ROI containing keys, excluding casing/floor."""
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bright = gray >= int(np.clip(brightness_threshold, 1, 254))

    row_profile = bright.mean(axis=1).astype(np.float32)
    row_profile = cv2.GaussianBlur(
        row_profile.reshape(-1, 1), (1, 9), 0
    ).ravel()
    candidate_rows = row_profile >= float(
        np.clip(minimum_bright_fraction, 0.05, 0.90)
    )
    changes = np.diff(
        np.pad(candidate_rows, (1, 1), constant_values=False).astype(np.int16)
    )
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    runs = [
        (int(end - start + 1), int(start), int(end))
        for start, end in zip(starts, ends)
        if end - start + 1 >= height * 0.12
    ]
    if not runs:
        return None
    _run_height, top, bottom = max(runs)

    # The lower part contains continuous white keys without black-key gaps,
    # making the exact left/right ends much easier to isolate.
    lower_top = top + int(round((bottom - top + 1) * 0.58))
    lower_band = gray[lower_top : bottom + 1]
    if lower_band.size == 0:
        return None
    column_profile = (
        lower_band >= max(80, brightness_threshold - 20)
    ).mean(axis=0).astype(np.float32)
    smooth_width = max(5, int(round(width / 180.0)) | 1)
    column_profile = cv2.GaussianBlur(
        column_profile.reshape(1, -1), (smooth_width, 1), 0
    ).ravel()
    candidate_columns = column_profile >= 0.40
    column_changes = np.diff(
        np.pad(candidate_columns, (1, 1), constant_values=False).astype(np.int16)
    )
    column_starts = np.flatnonzero(column_changes == 1)
    column_ends = np.flatnonzero(column_changes == -1) - 1
    column_runs = [
        (int(end - start + 1), int(start), int(end))
        for start, end in zip(column_starts, column_ends)
        if end - start + 1 >= width * 0.45
    ]
    if not column_runs:
        return None
    run_width, left, right = max(column_runs)
    key_height = bottom - top + 1
    if key_height <= 0 or run_width / key_height < 4.0:
        return None

    if verbose:
        print(
            "keyboard_detection=tight_key_bed_roi "
            f"x={left} y={top} width={run_width} height={key_height}"
        )
    return np.array(
        [[left, top], [right, top], [right, bottom], [left, bottom]],
        dtype=np.float32,
    )


def _video_calibration(
    frame: np.ndarray, args
) -> tuple[np.ndarray, bool]:
    if args.roi:
        x, y, width, height = args.roi
        return np.array(
            [[x, y], [x + width - 1, y], [x + width - 1, y + height - 1], [x, y + height - 1]],
            dtype=np.float32,
        ), False
    points = None if args.manual else detect_keyboard_corners(frame)
    tight_points = None
    if not args.manual:
        tight_points = _detect_axis_aligned_key_bed(
            frame,
            args.keyboard_brightness_threshold,
            args.keyboard_min_bright_fraction,
        )
        if tight_points is None:
            # Some cameras expose white keys closer to mid-gray (for example
            # cool LED lighting). Retry automatically instead of requiring a
            # per-video ROI argument in batch mode.
            fallback_threshold = min(
                int(args.keyboard_brightness_threshold), 110
            )
            tight_points = _detect_axis_aligned_key_bed(
                frame,
                fallback_threshold,
                args.keyboard_min_bright_fraction,
            )
            if tight_points is not None:
                print(
                    "keyboard_detection=low_exposure_fallback "
                    f"brightness_threshold={fallback_threshold}"
                )
        if points is not None and tight_points is not None:
            detected_height = float(
                np.max(points[:, 1]) - np.min(points[:, 1])
            )
            tight_height = float(
                np.max(tight_points[:, 1]) - np.min(tight_points[:, 1])
            )
            detected_top = float(np.min(points[:, 1]))
            detected_bottom = float(np.max(points[:, 1]))
            tight_top = float(np.min(tight_points[:, 1]))
            tight_bottom = float(np.max(tight_points[:, 1]))
            vertical_tolerance = max(3.0, tight_height * 0.08)
            if (
                detected_height > tight_height * 1.18
                or detected_top < tight_top - vertical_tolerance
                or detected_bottom > tight_bottom + vertical_tolerance
            ):
                points = tight_points
                print("keyboard_detection=override_loose_detection")
    if points is None and not args.no_display:
        points = select_keyboard_corners(frame)
    if points is None:
        points = tight_points
    if points is None:
        raise ValueError("Cannot locate keyboard in the video; provide --roi x,y,width,height")
    top_edge = points[1] - points[0]
    oblique = abs(float(np.degrees(np.arctan2(top_edge[1], top_edge[0])))) >= 12.0
    return points.astype(np.float32), oblique


def _normalised_keyboard(
    frame: np.ndarray,
    points: np.ndarray,
    args,
    oblique: bool,
) -> tuple[np.ndarray, np.ndarray]:
    transform = perspective_matrix(points, args.width, args.height)
    keyboard = cv2.warpPerspective(frame, transform, (args.width, args.height))
    keyboard, orientation = normalize_keyboard_orientation(
        keyboard, return_transform=True
    )
    transform = orientation @ transform
    if oblique:
        keyboard, direction = normalize_keyboard_note_direction(
            keyboard, return_transform=True
        )
        transform = direction @ transform
    return keyboard, transform


def _keyboard_vertical_shear(
    frame: np.ndarray, points: np.ndarray
) -> float:
    """Estimate dx/dy of repeated key edges inside a candidate quadrilateral."""
    x0 = max(0, int(np.floor(points[:, 0].min())))
    x1 = min(frame.shape[1], int(np.ceil(points[:, 0].max())) + 1)
    y0 = max(0, int(np.floor(points[:, 1].min())))
    y1 = min(frame.shape[0], int(np.ceil(points[:, 1].max())) + 1)
    if x1 - x0 < 40 or y1 - y0 < 30:
        return 0.0
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 45, 135)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 360.0, threshold=max(18, (y1 - y0) // 5),
        minLineLength=max(18, int((y1 - y0) * 0.28)),
        maxLineGap=max(4, int((y1 - y0) * 0.06)),
    )
    if lines is None:
        return 0.0
    shears = []
    for x_start, y_start, x_end, y_end in np.asarray(lines).reshape(-1, 4):
        dy = float(y_end - y_start)
        dx = float(x_end - x_start)
        if abs(dy) >= max(15.0, (y1 - y0) * 0.25) and abs(dx / dy) <= 0.30:
            shears.append(dx / dy)
    if len(shears) < 8:
        return 0.0
    values = np.asarray(shears, dtype=np.float64)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    reliable = np.abs(values - median) <= max(0.015, 3.0 * mad)
    return float(np.median(values[reliable])) if reliable.any() else 0.0


def _refine_key_bed_from_black_pattern(
    frame: np.ndarray, points: np.ndarray, white_key_count: int
) -> tuple[np.ndarray, float] | None:
    """Fit keyboard x-span from the ordered 36-black-key musical pattern."""
    if white_key_count != 52:
        return None
    left = int(round(float(points[:, 0].min())))
    right = int(round(float(points[:, 0].max())))
    top = int(round(float(points[:, 1].min())))
    bottom = int(round(float(points[:, 1].max())))
    left, top = max(0, left), max(0, top)
    right = min(frame.shape[1] - 1, right)
    bottom = min(frame.shape[0] - 1, bottom)
    width = right - left + 1
    height = bottom - top + 1
    if width < 260 or height < 45:
        return None
    gray = cv2.cvtColor(frame[top:bottom + 1, left:right + 1], cv2.COLOR_BGR2GRAY)
    band = gray[int(height * 0.08):max(int(height * 0.48), 2)]
    profile = cv2.GaussianBlur(band.mean(axis=0).astype(np.float32)[None, :], (5, 1), 0)[0]
    threshold, _ = cv2.threshold(
        profile.astype(np.uint8)[:, None], 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    dark = (profile <= min(float(threshold), 150.0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark[None, :], cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))[0]
    changes = np.diff(np.r_[0, dark, 0].astype(np.int16))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1) - 1
    nominal_white = width / 52.0
    centers = np.asarray([
        left + (start + end) / 2.0
        for start, end in zip(starts, ends)
        if nominal_white * 0.28 <= end - start + 1 <= nominal_white * 0.95
    ], dtype=np.float64)
    if len(centers) < 34:
        return None
    black_after = {"A", "C", "D", "F", "G"}
    notes = make_white_note_names("A0", 52)
    expected_indices = np.asarray([
        index for index in range(1, 52)
        if notes[index - 1][0] in black_after
    ], dtype=np.float64)
    if len(expected_indices) != 36:
        return None
    best = None
    for start in range(max(1, len(centers) - 36 + 1)):
        observed = centers[start:start + 36]
        if len(observed) != 36:
            continue
        design = np.column_stack([np.ones(36), expected_indices])
        intercept, spacing = np.linalg.lstsq(design, observed, rcond=None)[0]
        residual = observed - (intercept + spacing * expected_indices)
        error = float(np.median(np.abs(residual)) / max(spacing, 1e-6))
        if (
            0.88 * nominal_white <= spacing <= 1.12 * nominal_white
            and (best is None or error < best[0])
        ):
            best = (error, float(intercept), float(spacing))
    if best is None or best[0] > 0.16:
        return None
    error, fitted_left, spacing = best
    fitted_right = fitted_left + spacing * 52.0
    if fitted_left < -frame.shape[1] * 0.03 or fitted_right > frame.shape[1] * 1.03:
        return None
    refined = points.copy().astype(np.float32)
    refined[[0, 3], 0] = float(np.clip(fitted_left, 0, frame.shape[1] - 1))
    refined[[1, 2], 0] = float(np.clip(fitted_right, 0, frame.shape[1] - 1))
    return refined, error


def _keyboard_geometry_candidates(
    frame: np.ndarray, args
) -> list[tuple[str, np.ndarray, bool]]:
    """Return independent automatic ROI/perspective candidates for one frame."""
    if args.roi or args.manual:
        points, oblique = _video_calibration(frame, args)
        return [("explicit", points, oblique)]

    candidates: list[tuple[str, np.ndarray, bool]] = []
    detected = detect_keyboard_corners(frame)
    if detected is not None:
        detected = detected.astype(np.float32)
        top_angle = abs(float(np.degrees(np.arctan2(
            *(detected[1] - detected[0])[::-1]
        ))))
        left_depth = float(np.linalg.norm(detected[3] - detected[0]))
        right_depth = float(np.linalg.norm(detected[2] - detected[1]))
        depth_ratio = max(left_depth, right_depth) / max(
            1.0, min(left_depth, right_depth)
        )
        top_width = float(np.linalg.norm(detected[1] - detected[0]))
        bottom_width = float(np.linalg.norm(detected[2] - detected[3]))
        width_ratio = max(top_width, bottom_width) / max(
            1.0, min(top_width, bottom_width)
        )
        # Even a sub-degree tilt accumulates several pixels across 88 keys.
        # Treat it as perspective instead of waiting for an obviously diagonal
        # keyboard. Reject collapsed bright strips before adding the candidate.
        minimum_depth = min(left_depth, right_depth)
        vertical_shear = _keyboard_vertical_shear(frame, detected)
        oblique = (
            top_angle >= 0.25
            or depth_ratio >= 1.025
            or width_ratio >= 1.02
            or abs(vertical_shear) >= 0.012
        )
        geometry_valid = (
            minimum_depth >= frame.shape[0] * 0.08
            and abs(float(cv2.contourArea(detected)))
            >= frame.shape[0] * frame.shape[1] * 0.025
        )
        if geometry_valid:
            candidates.append(("perspective", detected, oblique))
        if geometry_valid and oblique:
            refined = refine_corners_to_white_key_bed(
                frame, detected, enforce_parallel=False
            )
            if refined is not None:
                candidates.append(("perspective_refined", refined, True))

    for label, threshold in (
        ("bright_key_bed", int(args.keyboard_brightness_threshold)),
        ("low_exposure_key_bed", min(int(args.keyboard_brightness_threshold), 110)),
    ):
        points = _detect_axis_aligned_key_bed(
            frame, threshold, args.keyboard_min_bright_fraction,
            verbose=False,
        )
        if points is not None:
            points = points.astype(np.float32)
            oblique = abs(_keyboard_vertical_shear(frame, points)) >= 0.012
            candidates.append((label, points, oblique))
            pattern_fit = _refine_key_bed_from_black_pattern(
                frame, points, args.white_keys
            )
            if pattern_fit is not None:
                pattern_points, _pattern_error = pattern_fit
                candidates.append((
                    f"{label}_black_pattern",
                    pattern_points,
                    oblique,
                ))

    unique: list[tuple[str, np.ndarray, bool]] = []
    for candidate in candidates:
        if not any(
            candidate[2] == existing[2]
            and np.max(np.abs(candidate[1] - existing[1])) < 2.0
            for existing in unique
        ):
            unique.append(candidate)
    return unique


def _calibrate_fixed_keyboard(
    capture: cv2.VideoCapture,
    first_frame: np.ndarray,
    args,
) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray, np.ndarray, float]:
    """Select the best independent frame/geometry calibration candidate."""
    calibration_frames = max(1, int(args.keyboard_calibration_frames))
    candidates = [first_frame]
    for _ in range(calibration_frames - 1):
        ok, frame = capture.read()
        if not ok:
            break
        candidates.append(frame)

    best = None
    best_score = float("-inf")
    # Inspect several opening frames rather than trusting frame zero. This is
    # bounded for Raspberry Pi startup cost while still escaping hands/glare.
    sample_count = min(len(candidates), 10)
    sample_indices = sorted(set(np.linspace(
        0, len(candidates) - 1, sample_count, dtype=int
    ).tolist()))
    evaluated = 0
    for index in sample_indices:
        frame = candidates[index]
        for geometry_name, points, oblique in _keyboard_geometry_candidates(
            frame, args
        ):
            key_tracker = PianoKeyTracker(
                args.white_keys,
                args.first_note,
                prefer_observed_runs=oblique,
                boundary_refinement_strength=args.key_boundary_refinement,
                boundary_max_shift_ratio=args.key_boundary_max_shift,
                black_center_max_shift_ratio=args.black_key_max_shift,
            )
            keyboard, transform = _normalised_keyboard(
                frame, points, args, oblique
            )
            annotated, info = key_tracker.annotate(keyboard)
            evaluated += 1
            black_count = int(info["black_key_candidates"])
            white_count = int(info["white_keys"])
            boundary_fit_error = float(info.get("boundary_fit_error", 1.0))
            black_fit_error = float(info.get("black_fit_error", 1.0))
            score = (
                2.0 * min(1.0, white_count / max(1, args.white_keys))
                + min(1.0, black_count / 36.0)
                - abs(black_count - 36) / 72.0
                - boundary_fit_error * 3.0
                - black_fit_error * 2.0
            )
            selection_score = score
            if selection_score > best_score:
                best_score = selection_score
                best = (
                    index, frame, keyboard, annotated, info, transform,
                    points, oblique, geometry_name,
                )

    if best is None:
        raise RuntimeError("Keyboard calibration did not produce a key layout")
    (
        index, frame, keyboard, annotated, info, transform,
        points, oblique, geometry_name,
    ) = best
    layer, mask = build_keyboard_annotation_layer(
        frame.shape, keyboard, annotated, transform
    )
    white_count = int(info["white_keys"])
    black_count = int(info["black_key_candidates"])
    boundary_fit_error = float(info.get("boundary_fit_error", 1.0))
    black_fit_error = float(info.get("black_fit_error", 1.0))
    # Fit errors are measured in fractions of one white-key width. A linear
    # cutoff used to collapse otherwise usable, visibly aligned layouts under
    # subtitles/compression. This robust curve still penalises large errors
    # without treating a 0.16-key seam residual as near-total failure.
    seam_confidence = float(np.exp(-boundary_fit_error / 0.18))
    black_alignment_confidence = float(
        np.exp(-black_fit_error / 0.12)
    )
    keyboard_confidence = float(
        min(1.0, white_count / max(1, args.white_keys))
        * min(1.0, black_count / 36.0)
        * seam_confidence
        * black_alignment_confidence
    )
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    print(
        "[KEYBOARD CALIBRATION LOCKED] "
        f"source_frame={index} samples={len(candidates)} "
        f"candidates={evaluated} geometry={geometry_name} "
        f"oblique={oblique} "
        f"white={white_count} black={black_count} "
        f"seam_error={boundary_fit_error:.4f} "
        f"black_error={black_fit_error:.4f} "
        f"confidence={keyboard_confidence:.3f}"
    )
    return points, transform, info, layer, mask, keyboard_confidence


def _composite_translated_annotation(
    frame: np.ndarray,
    layer: np.ndarray,
    mask: np.ndarray,
    translation: np.ndarray,
) -> None:
    """Move the complete locked overlay without deforming individual keys."""
    dx, dy = np.rint(translation).astype(int)
    height, width = frame.shape[:2]
    sx0, sy0 = max(0, -dx), max(0, -dy)
    sx1, sy1 = min(width, width - dx), min(height, height - dy)
    if sx0 >= sx1 or sy0 >= sy1:
        return
    destination = frame[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx]
    source = layer[sy0:sy1, sx0:sx1]
    source_mask = mask[sy0:sy1, sx0:sx1]
    destination[source_mask] = source[source_mask]


def _draw_finger_notes(
    frame: np.ndarray, records: list[dict]
) -> np.ndarray:
    output = frame.copy()
    for item in records:
        active = bool(item["active"])
        pressure_active = item.get("analysis_mode") == "pressure" and active
        color = (40, 40, 255) if pressure_active else (0, 210, 255)
        point = (int(item["stable_x"]), int(item["stable_y"]))
        cv2.circle(output, point, 7 if pressure_active else 5, color, -1, cv2.LINE_AA)
        note_confidence = float(item.get("note_confidence", 0.0))
        if item.get("note") is not None:
            label = f'{item["finger"]}:{item["note"]} {note_confidence:.0%}'
            if item.get("pressure_delta") is not None:
                label += f' dP={item["pressure_delta"]:.0f}'
            cv2.putText(
                output, label, (point[0] + 7, max(16, point[1] - 7)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
            )
    return output


def _note_position_confidence(
    keyboard_point: tuple[float, float],
    key: dict[str, object] | None,
    accepted: bool,
) -> float:
    """Estimate how safely the fingertip lies inside the selected key."""
    if key is None:
        return 0.0
    polygon = np.asarray(key["polygon"], dtype=np.float32)
    distance = float(cv2.pointPolygonTest(polygon, keyboard_point, True))
    if distance < 0:
        return 0.0
    _x, _y, width, _height = cv2.boundingRect(polygon.astype(np.int32))
    safe_margin = max(2.0, width * 0.30)
    interior = float(np.clip(distance / safe_margin, 0.0, 1.0))
    confidence = 0.55 + 0.45 * interior
    if not accepted:
        confidence *= 0.75
    return float(np.clip(confidence, 0.0, 1.0))


def _save_recognition(rows: list[dict], args) -> None:
    fields = [
        "frame_index", "timestamp_ms", "frame_width", "frame_height",
        "hand", "finger", "raw_x", "raw_y", "stable_x", "stable_y",
        "hand_confidence", "keyboard_confidence", "position_confidence",
        "note_confidence", "confidence", "note",
        "key_type", "active", "pressed", "analysis_mode", "pressure_fsr",
        "pressure_baseline", "pressure_delta", "pressure_threshold",
        "pressure_calibrated",
    ]
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as stream:
        json.dump(rows, stream, ensure_ascii=False, indent=2)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def process_video(args) -> int:
    if not args.video.exists():
        raise FileNotFoundError(f"Cannot read video: {args.video}")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    ok, first_frame = capture.read()
    if not ok:
        capture.release()
        raise RuntimeError("Video contains no readable frame")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30.0
    frame_height, frame_width = first_frame.shape[:2]
    interval = max(1, int(args.analyze_every))
    if args.analysis_fps:
        interval = max(1, int(round(fps / max(0.01, args.analysis_fps))))
    (
        calibration_points,
        original_to_keyboard,
        key_info,
        annotation_layer,
        annotation_mask,
        keyboard_confidence,
    ) = _calibrate_fixed_keyboard(capture, first_frame, args)

    corner_tracker = KeyboardCornerTracker(smoothing=0.82)
    keyboard_tracking_active = corner_tracker.initialize(
        first_frame, calibration_points
    )
    keyboard_translation = np.zeros(2, dtype=np.float64)
    translation_samples: deque[np.ndarray] = deque(maxlen=5)
    tracking_confidence = 1.0 if keyboard_tracking_active else 0.0
    translation_deadband = 1.25
    motion_check_interval = 5

    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot create video: {args.output_video}")

    hand_tracker = HandTracker(args.model)
    pressure_receiver = None
    if args.pressure:
        pressure_receiver = PressureReceiver(
            args.pressure_host, args.pressure_port, args.pressure_threshold,
            args.pressure_baseline_samples,
        ).start()

    rows: list[dict] = []
    latest_records: list[dict] = []
    latest_note_results: dict[tuple[str, str], dict] = {}
    last_detected_hand_result: dict | None = None
    last_detected_hand_frame = -1000
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp_ms = int(round(frame_index * 1000.0 / fps))
            is_analysis_frame = frame_index % interval == 0

            if (
                keyboard_tracking_active
                and frame_index > 0
                and frame_index % motion_check_interval == 0
            ):
                tracked_points, candidate_confidence = corner_tracker.update(frame)
                if tracked_points is not None and candidate_confidence >= 0.70:
                    corner_offsets = (
                        tracked_points - calibration_points
                    ).astype(np.float64)
                    raw_translation = np.median(corner_offsets, axis=0)
                    translation_residual = np.linalg.norm(
                        corner_offsets - raw_translation, axis=1
                    )
                    # Real camera translation moves all four keyboard corners
                    # together. Hand contamination or local optical-flow drift
                    # deforms them inconsistently and is ignored.
                    coherent_translation = float(
                        np.max(translation_residual)
                    ) <= 1.25
                    if coherent_translation:
                        translation_samples.append(raw_translation)
                    else:
                        translation_samples.clear()
                    if translation_samples:
                        stable_translation = np.median(
                            np.stack(translation_samples), axis=0
                        )
                        sample_spread = max(
                            float(np.linalg.norm(sample - stable_translation))
                            for sample in translation_samples
                        )
                        change = stable_translation - keyboard_translation
                        # A stationary image stays pixel-perfectly locked.
                        if (
                            len(translation_samples) >= 3
                            and sample_spread <= 0.65
                            and float(np.linalg.norm(change)) >= translation_deadband
                            and float(np.linalg.norm(change)) <= 4.0
                        ):
                            keyboard_translation = stable_translation
                    tracking_confidence = candidate_confidence
            inverse_translation = np.array(
                [[1.0, 0.0, -keyboard_translation[0]],
                 [0.0, 1.0, -keyboard_translation[1]],
                 [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            current_original_to_keyboard = (
                original_to_keyboard @ inverse_translation
            )

            # Hand landmarks must be updated on every video frame so fingertip
            # markers keep moving even when note lookup is intentionally sparse.
            hand_result = hand_tracker.detect_hands(
                frame, timestamp_ms, frame_index
            )
            apply_pressure(
                hand_result,
                pressure_receiver.snapshot() if pressure_receiver else None,
            )
            if hand_result["hands"]:
                last_detected_hand_result = hand_result
                last_detected_hand_frame = frame_index

            if is_analysis_frame:
                analysis_hand_result = hand_result
                if (
                    not hand_result["hands"]
                    and last_detected_hand_result is not None
                    and frame_index - last_detected_hand_frame <= 5
                ):
                    analysis_hand_result = last_detected_hand_result
                    print(
                        "  hand_sampling=recent_valid_frame "
                        f"age={frame_index - last_detected_hand_frame}"
                    )
                print(
                    f"[NOTE ANALYSIS] frame={frame_index} "
                    f"timestamp_ms={timestamp_ms} "
                    f"keyboard_shift=({keyboard_translation[0]:.2f},"
                    f"{keyboard_translation[1]:.2f}) "
                    f"tracking_confidence={tracking_confidence:.3f}"
                )
                for hand in analysis_hand_result["hands"]:
                    # Pressure-assisted practice currently uses one right-hand
                    # glove.  Keep ordinary sampled analysis two-handed, but
                    # do not let a detected left hand create pressure records.
                    if args.pressure and hand.get("hand") != "Right":
                        continue
                    for finger_name, tip in hand["fingertips"].items():
                        # In pressure mode an analysis row represents a real
                        # glove press, not merely a visually detected fingertip.
                        # Missing packets, an unfinished baseline, and values
                        # below the threshold must therefore produce no row.
                        if args.pressure and (
                            tip.get("pressure_fsr") is None
                            or not bool(tip.get("pressure_calibrated", False))
                            or not bool(tip.get("pressed", False))
                        ):
                            continue
                        keyboard_point = original_point_to_keyboard(
                            (tip["stable_x"], tip["stable_y"]),
                            current_original_to_keyboard,
                        )
                        key = find_key_at_keyboard_point(keyboard_point, key_info)
                        pressed = bool(tip.get("pressed", False))
                        active = (pressed and key is not None) if args.pressure else key is not None
                        position_confidence = _note_position_confidence(
                            keyboard_point, key, bool(tip.get("accepted", True))
                        )
                        note_confidence = float(
                            (
                                hand["hand_score"]
                                * keyboard_confidence
                                * position_confidence
                            ) ** (1.0 / 3.0)
                            if key is not None
                            else 0.0
                        )
                        record = {
                            "frame_index": frame_index,
                            "timestamp_ms": timestamp_ms,
                            "frame_width": frame_width,
                            "frame_height": frame_height,
                            "hand": hand["hand"],
                            "finger": finger_name,
                            "raw_x": tip["raw_x"], "raw_y": tip["raw_y"],
                            "stable_x": tip["stable_x"], "stable_y": tip["stable_y"],
                            "hand_confidence": float(hand["hand_score"]),
                            "keyboard_confidence": keyboard_confidence,
                            "position_confidence": position_confidence,
                            "note_confidence": note_confidence,
                            "confidence": note_confidence,
                            "note": key["note"] if key else None,
                            "key_type": key["key_type"] if key else None,
                            "active": active, "pressed": pressed,
                            "analysis_mode": "pressure" if args.pressure else "sampled",
                            "pressure_fsr": tip.get("pressure_fsr"),
                            "pressure_baseline": tip.get("pressure_baseline"),
                            "pressure_delta": tip.get("pressure_delta"),
                            "pressure_threshold": tip.get("pressure_threshold"),
                            "pressure_calibrated": tip.get("pressure_calibrated"),
                        }
                        latest_note_results[(hand["hand"], finger_name)] = record
                        rows.append(record)

                        note_text = record["note"] or "None"
                        print(
                            f"  {record['hand']:>5} {record['finger']:<6} "
                            f"note={note_text:<4} "
                            f"note_confidence={record['note_confidence']:.3f} "
                            f"hand={record['hand_confidence']:.3f} "
                            f"keyboard={record['keyboard_confidence']:.3f} "
                            f"position={record['position_confidence']:.3f} "
                            f"pressed={record['pressed']}"
                        )

            # Combine current-frame fingertip coordinates with the most recent
            # (every-N-frame) note result. Only the note is held; points move.
            latest_records = []
            for hand in hand_result["hands"]:
                if args.pressure and hand.get("hand") != "Right":
                    continue
                for finger_name, tip in hand["fingertips"].items():
                    cached = latest_note_results.get(
                        (hand["hand"], finger_name), {}
                    )
                    current = {
                        **cached,
                        "frame_index": frame_index,
                        "timestamp_ms": timestamp_ms,
                        "frame_width": frame_width,
                        "frame_height": frame_height,
                        "hand": hand["hand"],
                        "finger": finger_name,
                        "raw_x": tip["raw_x"],
                        "raw_y": tip["raw_y"],
                        "stable_x": tip["stable_x"],
                        "stable_y": tip["stable_y"],
                        "hand_confidence": float(hand["hand_score"]),
                        "note": (
                            cached.get("note")
                            if not args.pressure or bool(tip.get("pressed", False))
                            else None
                        ),
                        "active": (
                            bool(tip.get("pressed", False))
                            and cached.get("note") is not None
                            if args.pressure
                            else cached.get("note") is not None
                        ),
                        "pressed": bool(tip.get("pressed", False)),
                        "pressure_fsr": tip.get("pressure_fsr"),
                        "pressure_baseline": tip.get("pressure_baseline"),
                        "pressure_delta": tip.get("pressure_delta"),
                        "pressure_threshold": tip.get("pressure_threshold"),
                        "pressure_calibrated": tip.get("pressure_calibrated"),
                    }
                    latest_records.append(current)

            display = frame.copy()
            if annotation_layer is not None and annotation_mask is not None:
                _composite_translated_annotation(
                    display, annotation_layer, annotation_mask,
                    keyboard_translation,
                )
            display = _draw_finger_notes(display, latest_records)
            writer.write(display)
            if not args.no_display:
                cv2.imshow("Piano + hand recognition | Q quit", display)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
            frame_index += 1
    finally:
        capture.release()
        writer.release()
        hand_tracker.close()
        if pressure_receiver is not None:
            pressure_receiver.close()
        cv2.destroyAllWindows()
    _save_recognition(rows, args)
    valid_note_rows = [row for row in rows if row.get("note") is not None]
    if valid_note_rows:
        overall_confidence = float(np.mean([
            row["note_confidence"] for row in valid_note_rows
        ]))
        average_hand_confidence = float(np.mean([
            row["hand_confidence"] for row in valid_note_rows
        ]))
        average_keyboard_confidence = float(np.mean([
            row["keyboard_confidence"] for row in valid_note_rows
        ]))
        average_position_confidence = float(np.mean([
            row["position_confidence"] for row in valid_note_rows
        ]))
    else:
        overall_confidence = 0.0
        average_hand_confidence = 0.0
        average_keyboard_confidence = float(keyboard_confidence)
        average_position_confidence = 0.0

    print("=" * 58)
    print("分析完成")
    print(f"有效音名辨識筆數：{len(valid_note_rows)}")
    print(f"平均手部信心值：{average_hand_confidence:.3f}")
    print(f"平均琴鍵信心值：{average_keyboard_confidence:.3f}")
    print(f"平均位置信心值：{average_position_confidence:.3f}")
    print(
        f"整體信心值（各次辨識綜合信心值的平均）：{overall_confidence:.3f} "
        f"({overall_confidence:.1%})"
    )
    print("=" * 58)
    print(f"analysed_rows={len(rows)} interval={interval}")
    print(f"saved_video={args.output_video}")
    print(f"saved_csv={args.output_csv}")
    print(f"saved_json={args.output_json}")
    return 0


def process_video_directory(args) -> int:
    """Analyse every video in a folder and keep outputs separated by name."""
    input_directory = args.input_dir
    if not input_directory.exists() or not input_directory.is_dir():
        raise NotADirectoryError(
            f"Cannot read input video directory: {input_directory}"
        )
    supported_extensions = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
    videos = sorted(
        path for path in input_directory.iterdir()
        if path.is_file() and path.suffix.lower() in supported_extensions
    )
    if not videos:
        raise FileNotFoundError(
            f"No supported videos found in: {input_directory}"
        )

    failures: list[tuple[Path, Exception]] = []
    summaries: list[dict[str, object]] = []
    print(f"批次分析影片數量：{len(videos)}")
    for index, video in enumerate(videos, start=1):
        print("#" * 70)
        print(f"開始分析第 {index}/{len(videos)} 部影片：{video.name}")
        print("#" * 70)
        video_args = argparse.Namespace(**vars(args))
        video_args.video = video
        output_prefix = OUTPUT_DIR / video.stem
        video_args.output_video = output_prefix.with_name(
            f"{video.stem}_recognition.mp4"
        )
        video_args.output_csv = output_prefix.with_name(
            f"{video.stem}_recognition.csv"
        )
        video_args.output_json = output_prefix.with_name(
            f"{video.stem}_recognition.json"
        )
        try:
            process_video(video_args)
            with video_args.output_json.open(encoding="utf-8") as stream:
                result_rows = json.load(stream)
            valid_rows = [
                row for row in result_rows if row.get("note") is not None
            ]
            def average(field: str) -> float:
                return float(np.mean([
                    float(row.get(field, 0.0) or 0.0)
                    for row in valid_rows
                ])) if valid_rows else 0.0
            summaries.append({
                "video": video.name,
                "status": "成功",
                "valid_notes": len(valid_rows),
                "hand_confidence": average("hand_confidence"),
                "keyboard_confidence": average("keyboard_confidence"),
                "position_confidence": average("position_confidence"),
                "overall_confidence": average("note_confidence"),
            })
        except Exception as exc:
            failures.append((video, exc))
            summaries.append({
                "video": video.name, "status": "失敗",
                "valid_notes": 0, "hand_confidence": 0.0,
                "keyboard_confidence": 0.0,
                "position_confidence": 0.0,
                "overall_confidence": 0.0,
            })
            print(f"影片分析失敗：{video.name}：{exc}")

    print("#" * 70)
    print(
        f"批次分析完成：成功 {len(videos) - len(failures)} 部，"
        f"失敗 {len(failures)} 部"
    )
    for video, error in failures:
        print(f"  失敗：{video.name}：{error}")
    print("-" * 104)
    print(
        f"{'影片':<28} {'狀態':<6} {'有效筆數':>8} "
        f"{'手部':>9} {'琴鍵':>9} {'位置':>9} {'整體':>9}"
    )
    print("-" * 104)
    for summary in summaries:
        print(
            f"{str(summary['video']):<28} {str(summary['status']):<6} "
            f"{int(summary['valid_notes']):>8} "
            f"{float(summary['hand_confidence']):>8.1%} "
            f"{float(summary['keyboard_confidence']):>8.1%} "
            f"{float(summary['position_confidence']):>8.1%} "
            f"{float(summary['overall_confidence']):>8.1%}"
        )
    print("-" * 104)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_csv = OUTPUT_DIR / "batch_summary.csv"
    summary_json = OUTPUT_DIR / "batch_summary.json"
    summary_fields = [
        "video", "status", "valid_notes", "hand_confidence",
        "keyboard_confidence", "position_confidence",
        "overall_confidence",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summaries)
    with summary_json.open("w", encoding="utf-8") as stream:
        json.dump(summaries, stream, ensure_ascii=False, indent=2)
    print(f"批次信心值總表：{summary_csv}")
    print(f"批次信心值 JSON：{summary_json}")
    print(f"輸出資料夾：{OUTPUT_DIR}")
    print("#" * 70)
    return 1 if failures else 0


def main() -> int:
    args = build_parser().parse_args()
    parse_note(args.first_note)
    selected_inputs = sum(bool(value) for value in (
        args.image, args.video, args.input_dir
    ))
    if selected_inputs > 1:
        raise ValueError("Use only one of --image, --video and --input-dir")
    if args.input_dir:
        return process_video_directory(args)
    if args.video:
        return process_video(args)
    return process_image(args) if args.image else process_camera(args)


if __name__ == "__main__":
    raise SystemExit(main())
