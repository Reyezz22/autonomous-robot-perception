"""
Stop sign detector.

Looks for red regions on the right side of the camera frame and keeps the
one that best fits a stop sign. Color alone isn't enough (red lights, red
objects and reflections all show up in the mask), so every candidate also
has to pass shape tests and a "not a glowing bulb" test before it counts.

Steps for each frame:
    1. Crop to where a sign can actually appear.
    2. Threshold red in HSV and clean up the mask.
    3. Drop contours with the wrong size, aspect ratio or fill.
    4. Drop shapes that are too round, and red regions lit like a bulb.
    5. Fit an 8-sided polygon and score how close it is to a regular octagon.

Returns the single best detection, or None.
"""

import cv2
import numpy as np
import math


# ------------------------------------------------------------
# Red color range (HSV)
# ------------------------------------------------------------
# OpenCV hue runs 0-180 and red wraps around both ends, so red takes two
# ranges. The low range goes up to hue 22 so a sign that drifts toward
# orange under indoor lighting still makes it into the mask.

RED1_LOWER = np.array([0, 100, 70])
RED1_UPPER = np.array([22, 255, 255])

RED2_LOWER = np.array([170, 120, 70])
RED2_UPPER = np.array([180, 255, 255])


# ------------------------------------------------------------
# Size and shape limits for a candidate
# ------------------------------------------------------------

# Contour area as a fraction of the whole frame. The low end throws out
# specks; the high end throws out large red surfaces.
STOP_MIN_AREA = 0.0012
STOP_MAX_AREA = 0.15

# Bounding box width / height. A sign is close to square, with some room
# for seeing it at an angle.
STOP_MIN_ASPECT = 0.70
STOP_MAX_ASPECT = 1.40

# Contour area / bounding box area. Filters out thin or hollow shapes.
MIN_EXTENT = 0.40


# ------------------------------------------------------------
# Octagon fit
# ------------------------------------------------------------

# Every interior angle of a regular octagon is 135 degrees.
IDEAL_OCTAGON_ANGLE = 135.0
MAX_ANGLE_ERROR = 24.3

# There are two sets of limits. A far-away sign is only a few pixels per
# side, so its corners blur and the polygon fit is rougher. It gets looser
# limits than a sign at normal range.
NORMAL_MAX_SIDE_LENGTH_RATIO = 2.00
FAR_MAX_SIDE_LENGTH_RATIO = 2.30

NORMAL_MIN_SIDE_PIXELS = 6.0
NORMAL_MIN_OCTAGON_SCORE = 0.55
NORMAL_MIN_SHAPE_MATCH = 0.94

# Candidates smaller than this fraction of the frame count as "far".
FAR_OBJECT_AREA_RATIO = 0.004
FAR_MIN_SIDE_PIXELS = 1.3
FAR_MIN_OCTAGON_SCORE = 0.52
FAR_MIN_SHAPE_MATCH = 0.86


# ------------------------------------------------------------
# Circle rejection
# ------------------------------------------------------------
# Contour area / area of its smallest enclosing circle. A regular octagon
# fills about 90% of its circle and a true circle fills 100%, so anything
# above 95% is treated as round, like a light or a round sign.

MAX_CIRCLE_FILL = 0.95


# ------------------------------------------------------------
# Red traffic light rejection
# ------------------------------------------------------------
# A lit red bulb passes most of the shape tests, so it has to be caught by
# brightness instead. All "VALUE" thresholds are on the HSV V channel
# (0-255). See looks_like_red_light() for how they're combined.

# Bright across most of the region
RED_LIGHT_MEAN_VALUE = 190
RED_LIGHT_PEAK_VALUE = 228
RED_LIGHT_BRIGHT_RATIO = 0.18
RED_LIGHT_BRIGHT_PIXEL = 215

# Near-saturated pixels
RED_LIGHT_VERY_BRIGHT_PIXEL = 242
RED_LIGHT_VERY_BRIGHT_RATIO = 0.08

# Overexposed white center next to the red
RED_WHITE_MIN_VALUE = 235
RED_WHITE_MAX_SATURATION = 105
RED_MIN_WHITE_CORE_RATIO = 0.008

# Brighter in the middle than at the edges
RED_CENTER_INNER_FRACTION = 0.55
RED_CENTER_MIN_VALUE_DIFF = 22.0
RED_CENTER_MIN_RATIO = 1.10
RED_CENTER_MIN_INNER_VALUE = 205.0

# Enough hot pixels to reject on their own
RED_LIGHT_STRONG_HOT_RATIO = 0.14
RED_LIGHT_STRONG_WHITE_CORE_RATIO = 0.018

RED_WHITE_NEIGHBOR_KERNEL = np.ones((7, 7), np.uint8)


# ------------------------------------------------------------
# Mask cleanup kernels
# ------------------------------------------------------------

OPEN_KERNEL = np.ones((3, 3), np.uint8)
CLOSE_KERNEL = np.ones((5, 5), np.uint8)


def clean_mask(mask):
    """Remove small noise, then close small gaps inside red regions."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, OPEN_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, CLOSE_KERNEL)
    return mask


def get_red_mask(hsv):
    """Return a cleaned binary mask of red pixels from an HSV image."""
    red1 = cv2.inRange(hsv, RED1_LOWER, RED1_UPPER)
    red2 = cv2.inRange(hsv, RED2_LOWER, RED2_UPPER)
    red_mask = cv2.bitwise_or(red1, red2)

    return clean_mask(red_mask)


def looks_like_red_light(hsv, red_mask):
    """
    Return True if a red region looks like a lit bulb instead of paint.

    A painted sign reflects light fairly evenly. A lit bulb is brighter,
    tends to clip to white in the middle, and is brightest at its center.
    Any one of these four checks is enough to reject the region:

        normal_glow        bright across most of the red pixels
        blown_out_glow     very bright peak, plus clipped or white pixels
        center_glow        center clearly brighter than the edge
        strong_hot_source  a large share of clipped or white pixels
    """
    if hsv is None or hsv.size == 0:
        return False

    roi_area = hsv.shape[0] * hsv.shape[1]
    if roi_area <= 0:
        return False

    # Brightness of the red pixels only
    red_values = hsv[:, :, 2][red_mask > 0]
    if red_values.size == 0:
        return False

    mean_value = float(np.mean(red_values))
    peak_value = float(np.percentile(red_values, 90))
    bright_ratio = float(np.mean(red_values >= RED_LIGHT_BRIGHT_PIXEL))
    very_bright_ratio = float(np.mean(red_values >= RED_LIGHT_VERY_BRIGHT_PIXEL))

    # White-hot core. An overexposed bulb washes out to white in the middle,
    # and those pixels fall out of the red mask. So count bright,
    # low-saturation pixels that sit right next to the red ones.
    white_core = cv2.inRange(
        hsv,
        np.array([0, 0, RED_WHITE_MIN_VALUE]),
        np.array([180, RED_WHITE_MAX_SATURATION, 255])
    )
    red_neighborhood = cv2.dilate(red_mask, RED_WHITE_NEIGHBOR_KERNEL, iterations=1)
    white_near_red = cv2.bitwise_and(white_core, red_neighborhood)
    white_core_ratio = cv2.countNonZero(white_near_red) / float(roi_area)

    # Center glow. Compare red pixels inside a centered ellipse with the
    # red pixels outside it.
    h, w = hsv.shape[:2]
    yy, xx = np.ogrid[:h, :w]

    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    rx = max(w * RED_CENTER_INNER_FRACTION / 2.0, 1.0)
    ry = max(h * RED_CENTER_INNER_FRACTION / 2.0, 1.0)

    center_region = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0

    red_pixels = red_mask > 0
    inner_pixels = red_pixels & center_region
    outer_pixels = red_pixels & (~center_region)

    if np.count_nonzero(inner_pixels) > 0:
        inner_mean = float(np.mean(hsv[:, :, 2][inner_pixels]))
    else:
        inner_mean = 0.0

    if np.count_nonzero(outer_pixels) > 0:
        outer_mean = float(np.mean(hsv[:, :, 2][outer_pixels]))
    else:
        outer_mean = mean_value

    center_diff = inner_mean - outer_mean

    if outer_mean > 0:
        center_ratio = inner_mean / outer_mean
    else:
        center_ratio = 1.0

    center_glow = (
        inner_mean >= RED_CENTER_MIN_INNER_VALUE
        and center_diff >= RED_CENTER_MIN_VALUE_DIFF
        and center_ratio >= RED_CENTER_MIN_RATIO
    )

    normal_glow = (
        mean_value >= RED_LIGHT_MEAN_VALUE
        and peak_value >= RED_LIGHT_PEAK_VALUE
        and bright_ratio >= RED_LIGHT_BRIGHT_RATIO
    )

    blown_out_glow = (
        peak_value >= RED_LIGHT_PEAK_VALUE
        and (
            very_bright_ratio >= RED_LIGHT_VERY_BRIGHT_RATIO
            or white_core_ratio >= RED_MIN_WHITE_CORE_RATIO
        )
    )

    strong_hot_source = (
        very_bright_ratio >= RED_LIGHT_STRONG_HOT_RATIO
        or white_core_ratio >= RED_LIGHT_STRONG_WHITE_CORE_RATIO
    )

    return normal_glow or blown_out_glow or center_glow or strong_hot_source


def get_angle(p1, p2, p3):
    """Return the angle at corner p2, in degrees, between p1 and p3."""
    v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]], dtype=np.float32)
    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]], dtype=np.float32)

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 <= 0 or norm2 <= 0:
        return 0.0

    # Floating-point error can push the cosine just past +/-1, and acos()
    # fails on that, so clip it first.
    cosine = np.dot(v1, v2) / (norm1 * norm2)
    cosine = np.clip(cosine, -1.0, 1.0)

    return math.degrees(math.acos(cosine))


def score_octagon(approx, min_side_pixels, max_side_length_ratio):
    """
    Score how close an 8-point polygon is to a regular octagon.

    The shape is rejected outright if its angles are too far off, a side
    is too short, or the longest side is too long compared with the
    shortest. Anything that survives gets a 0-1 score. Most of the weight
    goes to the corner angles, and the rest to how even the sides are.

    Returns (score, geometry), or (0.0, None) if the shape is rejected.
    """
    if len(approx) != 8:
        return 0.0, None

    if not cv2.isContourConvex(approx):
        return 0.0, None

    points = [tuple(point[0]) for point in approx]

    # Interior angle at each corner, using the corners on either side
    angles = []
    for i in range(8):
        previous_point = points[(i - 1) % 8]
        current_point = points[i]
        next_point = points[(i + 1) % 8]
        angles.append(get_angle(previous_point, current_point, next_point))

    angle_errors = [abs(angle - IDEAL_OCTAGON_ANGLE) for angle in angles]
    mean_angle_error = float(np.mean(angle_errors))
    max_angle_error = float(np.max(angle_errors))
    angle_std = float(np.std(angles))

    # Side lengths, wrapping from the last corner back to the first
    side_lengths = []
    for i in range(8):
        p1 = np.array(points[i], dtype=np.float32)
        p2 = np.array(points[(i + 1) % 8], dtype=np.float32)
        side_lengths.append(float(np.linalg.norm(p2 - p1)))

    min_side = min(side_lengths)
    max_side = max(side_lengths)
    if min_side <= 0:
        return 0.0, None

    side_ratio = max_side / min_side
    mean_side = float(np.mean(side_lengths))
    side_std = float(np.std(side_lengths))

    # Spread of the side lengths relative to their average
    if mean_side > 0:
        side_cv = side_std / mean_side
    else:
        side_cv = 1.0

    # Hard limits
    if mean_angle_error > MAX_ANGLE_ERROR:
        return 0.0, None

    if min_side < min_side_pixels:
        return 0.0, None

    if side_ratio > max_side_length_ratio:
        return 0.0, None

    # Each term runs from 1 (perfect octagon) down to 0. The divisors are
    # where a term bottoms out: 35 degrees of angle spread, a 50-degree
    # worst corner, or side spread at 45% of the average.
    mean_angle_score = max(0.0, 1.0 - mean_angle_error / MAX_ANGLE_ERROR)
    consistency_score = max(0.0, 1.0 - angle_std / 35.0)
    worst_angle_score = max(0.0, 1.0 - max_angle_error / 50.0)
    side_score = max(0.0, 1.0 - (side_ratio - 1.0) / (max_side_length_ratio - 1.0))
    side_consistency_score = max(0.0, 1.0 - side_cv / 0.45)

    octagon_score = (
        0.45 * mean_angle_score
        + 0.20 * consistency_score
        + 0.10 * worst_angle_score
        + 0.15 * side_score
        + 0.10 * side_consistency_score
    )

    geometry = {
        "mean_angle_error": mean_angle_error,
        "max_angle_error": max_angle_error,
        "angle_std": angle_std,
        "side_ratio": side_ratio
    }

    return octagon_score, geometry


def find_best_octagon(contour, min_side_pixels, max_side_length_ratio):
    """
    Fit the contour with 8-point polygons and return the best-scoring one.

    approxPolyDP only gives exactly 8 points for the right epsilon, and
    that value changes with the sign's size, distance and how clean the
    mask is. Instead of guessing one value, this sweeps epsilon from 1% to
    4.5% of the perimeter and scores every 8-point result.

    Returns (polygon, score, geometry), or (None, 0.0, None).
    """
    # Fit the convex hull, not the raw contour, so small dents in the mask
    # don't turn into extra corners.
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)

    if perimeter <= 0:
        return None, 0.0, None

    epsilon_ratios = [
        0.010, 0.011, 0.012, 0.013, 0.014, 0.015, 0.016, 0.017, 0.018, 0.019,
        0.020, 0.021, 0.022, 0.023, 0.024, 0.025, 0.026, 0.027, 0.028, 0.029,
        0.030, 0.032, 0.034, 0.036, 0.038, 0.040, 0.042, 0.045
    ]

    best_approx = None
    best_score = 0.0
    best_geometry = None

    for epsilon_ratio in epsilon_ratios:
        approx = cv2.approxPolyDP(hull, epsilon_ratio * perimeter, True)

        if len(approx) != 8:
            continue

        score, geometry = score_octagon(approx, min_side_pixels, max_side_length_ratio)

        if score > best_score:
            best_score = score
            best_approx = approx
            best_geometry = geometry

    return best_approx, best_score, best_geometry


def detect_stop_sign(frame):
    """
    Find the most likely stop sign in a BGR camera frame.

    Returns a dict with the sign's box and center (in full-frame pixel
    coordinates) and a 0-1 confidence, or None if no candidate passes.
    """
    height, width = frame.shape[:2]
    frame_area = width * height

    # Only search where a sign can show up: the right half of the frame,
    # leaving off the top 5% and the bottom 20%.
    x_start = int(width * 0.50)
    x_end = width
    y_start = int(height * 0.05)
    y_end = int(height * 0.80)

    roi_frame = frame[y_start:y_end, x_start:x_end]
    if roi_frame.size == 0:
        return None

    # A light blur cuts sensor noise before thresholding.
    blurred = cv2.GaussianBlur(roi_frame, (3, 3), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    red_mask = get_red_mask(hsv)

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_detection = None
    best_score = 0.0

    for contour in contours:
        # Cheap checks first: size, bounding-box shape and fill
        area = cv2.contourArea(contour)
        if area <= 0:
            continue

        area_ratio = area / frame_area
        if not (STOP_MIN_AREA <= area_ratio <= STOP_MAX_AREA):
            continue

        x, y, box_w, box_h = cv2.boundingRect(contour)
        if box_w <= 0 or box_h <= 0:
            continue

        aspect_ratio = box_w / float(box_h)
        if not (STOP_MIN_ASPECT <= aspect_ratio <= STOP_MAX_ASPECT):
            continue

        box_area = box_w * box_h
        if box_area <= 0:
            continue

        extent = area / box_area
        if extent < MIN_EXTENT:
            continue

        # Too round to be an octagon
        _, radius = cv2.minEnclosingCircle(contour)
        if radius <= 0:
            continue

        circle_area = np.pi * radius * radius
        if circle_area <= 0:
            continue

        circle_fill = area / circle_area
        if circle_fill > MAX_CIRCLE_FILL:
            continue

        # A lit red traffic light
        candidate_hsv = hsv[y:y + box_h, x:x + box_w]
        candidate_red_mask = red_mask[y:y + box_h, x:x + box_w]

        if looks_like_red_light(candidate_hsv, candidate_red_mask):
            continue

        # Pick far or normal limits based on how big the candidate is.
        if area_ratio < FAR_OBJECT_AREA_RATIO:
            min_side_pixels = FAR_MIN_SIDE_PIXELS
            min_octagon_score = FAR_MIN_OCTAGON_SCORE
            min_shape_match = FAR_MIN_SHAPE_MATCH
            max_side_length_ratio = FAR_MAX_SIDE_LENGTH_RATIO
        else:
            min_side_pixels = NORMAL_MIN_SIDE_PIXELS
            min_octagon_score = NORMAL_MIN_OCTAGON_SCORE
            min_shape_match = NORMAL_MIN_SHAPE_MATCH
            max_side_length_ratio = NORMAL_MAX_SIDE_LENGTH_RATIO

        octagon, octagon_score, geometry = find_best_octagon(
            contour, min_side_pixels, max_side_length_ratio
        )

        if octagon is None:
            continue

        if octagon_score < min_octagon_score:
            continue

        # The fitted octagon should cover about the same area as the shape
        # it came from. A low match means the shape only loosely resembles
        # an octagon.
        contour_area = cv2.contourArea(contour)
        octagon_area = cv2.contourArea(octagon)
        if contour_area <= 0:
            continue

        shape_match = octagon_area / contour_area
        if shape_match < min_shape_match:
            continue

        # The final confidence is mostly the octagon score, with a small
        # bonus for a square box and a solid fill.
        square_score = max(0.0, 1.0 - abs(1.0 - aspect_ratio))
        extent_score = min(1.0, extent)

        final_score = (
            0.82 * octagon_score
            + 0.12 * square_score
            + 0.06 * extent_score
        )
        final_score = float(np.clip(final_score, 0.0, 1.0))

        final_x, final_y, final_w, final_h = cv2.boundingRect(octagon)

        if final_score > best_score:
            best_score = final_score

            # The box was found inside the cropped region, so shift it back
            # into full-frame coordinates for navigation.
            full_x = final_x + x_start
            full_y = final_y + y_start
            center_x = full_x + final_w // 2
            center_y = full_y + final_h // 2

            best_detection = {
                "object": "STOP_SIGN",
                "box": (full_x, full_y, final_w, final_h),
                "center": (center_x, center_y),
                "confidence": final_score
            }

    return best_detection
