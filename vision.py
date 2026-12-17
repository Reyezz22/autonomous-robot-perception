"""
Camera capture and the vision interface for navigation.

Grabs a frame from the Pi camera, runs the stop sign and traffic light
detectors on it, and packs the results into one dict of flags and
positions. Navigation only needs to call read_vision().

Run this file on its own to print detections live.
"""

from libcamera import Transform
from picamera2 import Picamera2

from stop_sign_detector import detect_stop_sign
from traffic_light_detector import detect_traffic_light


picam2 = None


def setup_camera():
    """Start the Pi camera once, using the sensor's full field of view."""
    global picam2

    if picam2 is not None:
        return

    picam2 = Picamera2()

    # The camera is an IMX219. Its native 640x480 mode only reads a cropped
    # patch of the sensor, so the view looks zoomed in. The 1640x1232 mode
    # bins the full 3280x2464 sensor instead. So frames are captured in
    # that full-view mode and scaled to 640x480, which keeps the
    # coordinates and search regions in the detectors unchanged.
    #
    # Picamera2's "RGB888" format stores pixels in B, G, R order, which is
    # what OpenCV expects, so frames go straight to the detectors.
    #
    # The camera is mounted upside down, so flipping both axes rotates
    # the image 180 degrees.
    camera_config = picam2.create_video_configuration(
        main={
            "size": (640, 480),
            "format": "RGB888"
        },
        sensor={
            "output_size": (1640, 1232),
            "bit_depth": 10
        },
        transform=Transform(
            hflip=1,
            vflip=1
        )
    )

    picam2.configure(camera_config)
    picam2.start()


def boxes_represent_same_object(box1, box2):
    """
    Return True if two (x, y, w, h) boxes are probably the same object.

    They match if they overlap by at least half of the smaller box, or if
    either box's center falls inside the other.
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # Intersection rectangle
    left = max(x1, x2)
    top = max(y1, y2)
    right = min(x1 + w1, x2 + w2)
    bottom = min(y1 + h1, y2 + h2)

    if right <= left or bottom <= top:
        return False

    overlap_area = (right - left) * (bottom - top)

    area1 = w1 * h1
    area2 = w2 * h2

    if area1 <= 0 or area2 <= 0:
        return False

    # Measured against the smaller box, so a small box sitting inside a big
    # one still counts as a match.
    smaller_area = min(area1, area2)
    overlap_ratio = overlap_area / smaller_area

    center1_x = x1 + w1 / 2
    center1_y = y1 + h1 / 2

    center2_x = x2 + w2 / 2
    center2_y = y2 + h2 / 2

    center1_inside_box2 = (
        x2 <= center1_x <= x2 + w2
        and y2 <= center1_y <= y2 + h2
    )

    center2_inside_box1 = (
        x1 <= center2_x <= x1 + w1
        and y1 <= center2_y <= y1 + h1
    )

    return (
        overlap_ratio >= 0.50
        or center1_inside_box2
        or center2_inside_box1
    )


def get_horizontal_position(center_x, frame_width):
    """Return LEFT, CENTER or RIGHT, splitting the frame into thirds."""
    if center_x is None:
        return None

    left_boundary = frame_width / 3
    right_boundary = 2 * frame_width / 3

    if center_x < left_boundary:
        return "LEFT"

    if center_x > right_boundary:
        return "RIGHT"

    return "CENTER"


def get_vision_data(frame):
    """Run both detectors on one frame and return the combined results."""
    _, frame_width = frame.shape[:2]

    stop_sign_data = detect_stop_sign(frame)
    traffic_light_data = detect_traffic_light(frame)

    # A stop sign is bright red, so the traffic light detector can mistake
    # it for a red light. If both detectors fired on the same spot, trust
    # the stop sign detector. It has already checked the octagon shape and
    # ruled out a glowing bulb.
    if stop_sign_data is not None and traffic_light_data is not None:
        if boxes_represent_same_object(
            stop_sign_data["box"],
            traffic_light_data["box"]
        ):
            if traffic_light_data["color"] == "RED":
                traffic_light_data = None

    vision_data = {
        "stop_sign": False,
        "red_light": False,
        "yellow_light": False,
        "green_light": False,

        "stop_sign_center": None,
        "traffic_light_center": None,

        "stop_sign_position": None,
        "traffic_light_position": None,

        # Full detector output, kept for debugging
        "stop_sign_data": stop_sign_data,
        "traffic_light_data": traffic_light_data
    }

    if stop_sign_data is not None:
        center_x, center_y = stop_sign_data["center"]

        vision_data["stop_sign"] = True
        vision_data["stop_sign_center"] = (center_x, center_y)
        vision_data["stop_sign_position"] = get_horizontal_position(center_x, frame_width)

    if traffic_light_data is not None:
        color = traffic_light_data["color"]
        center_x, center_y = traffic_light_data["center"]

        vision_data["traffic_light_center"] = (center_x, center_y)
        vision_data["traffic_light_position"] = get_horizontal_position(center_x, frame_width)

        if color == "RED":
            vision_data["red_light"] = True

        elif color == "YELLOW":
            vision_data["yellow_light"] = True

        elif color == "GREEN":
            vision_data["green_light"] = True

    return vision_data


def read_vision():
    """Capture one frame and return the vision results. This is the only call navigation needs."""
    setup_camera()

    frame = picam2.capture_array()

    return get_vision_data(frame)


def print_vision_data(vision_data):
    """Print whatever was detected, with its center and position."""
    if vision_data["stop_sign"]:
        print(
            f'STOP_SIGN = 1 | '
            f'Center = {vision_data["stop_sign_center"]} | '
            f'Position = {vision_data["stop_sign_position"]}'
        )

    if vision_data["red_light"]:
        print(
            f'RED_LIGHT = 1 | '
            f'Center = {vision_data["traffic_light_center"]} | '
            f'Position = {vision_data["traffic_light_position"]}'
        )

    elif vision_data["yellow_light"]:
        print(
            f'YELLOW_LIGHT = 1 | '
            f'Center = {vision_data["traffic_light_center"]} | '
            f'Position = {vision_data["traffic_light_position"]}'
        )

    elif vision_data["green_light"]:
        print(
            f'GREEN_LIGHT = 1 | '
            f'Center = {vision_data["traffic_light_center"]} | '
            f'Position = {vision_data["traffic_light_position"]}'
        )


def main():
    """Bench test: print detections continuously until Ctrl+C."""
    setup_camera()

    try:
        while True:
            frame = picam2.capture_array()
            vision_data = get_vision_data(frame)
            print_vision_data(vision_data)

    except KeyboardInterrupt:
        print("\nStopping...")

    finally:
        if picam2 is not None:
            picam2.stop()


if __name__ == "__main__":
    main()
