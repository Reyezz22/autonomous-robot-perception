# Autonomous Mobile Robot: Perception

Perception code for an autonomous mobile robot, built for my Electrical/Computer Engineering senior design project at Texas State University. The robot drives a small course and has to obey **stop signs** and **traffic lights** and stop for **obstacles** in its path.

This repo is the perception layer: camera-based stop sign and traffic light detection, plus time-of-flight obstacle sensing. Each part returns a simple dict that the navigation code reads every loop to decide whether to drive, slow down or stop.

Everything here is classical computer vision (OpenCV), with no machine learning model, so it runs in real time on a Raspberry Pi.

## How it fits together

```
 Pi camera ──► vision.py ──┬─► stop_sign_detector.py
                           └─► traffic_light_detector.py
                                          │
                                          ▼
                          stop_sign / red_light / yellow_light / green_light
                          + center and LEFT / CENTER / RIGHT position
                                          │
                                          ▼
 VL53L0X ───► tof_sensor.py ──► obstacle / slow_down / speed_scale ──►  navigation
```

Navigation stops if the ToF reports an obstacle **or** vision sees a stop sign, red light or yellow light. Otherwise it drives at `speed_scale` times normal speed.

## Modules

### `stop_sign_detector.py`
Finds red regions on the right side of the frame and keeps the one that best fits a stop sign. Red pixels alone match too many things, so each candidate has to pass several checks:

- **Size, aspect ratio and fill:** a roughly square, solid region of a sensible size
- **Not a circle:** a regular octagon fills about 90% of its enclosing circle, so shapes above 95% are rejected
- **Not a glowing bulb:** a lit red traffic light is rejected by brightness. The checks are overall glow, a clipped white center, and a center brighter than the edges.
- **Octagon fit:** the contour is simplified to an 8-point polygon over a sweep of tolerances. Each fit is scored on how close its corners are to 135° and how even its sides are.

Far-away signs are only a few pixels per side, so they're checked against looser geometry limits than close ones.

### `traffic_light_detector.py`
Finds a lit red, yellow or green bulb in the upper part of the frame, in two passes. The first uses strict thresholds to find bright, compact candidates. The second scores each color inside a candidate (pixel count × brightness²), requires a clear winner, and confirms the bulb is actually lit.

The tricky part is exposure. A lit bulb often clips to white in the middle, leaving only a colored ring. White pixels touching a colored halo are counted as that color, so a bright bulb still reads as one solid blob.

### `tof_sensor.py`
Forward obstacle detection with a **VL53L0X** time-of-flight sensor over I2C:

- **Stop** at 25 cm, and **slow down** linearly between 25 and 45 cm.
- **Hysteresis:** after stopping, the path must read clear past 30 cm for 0.75 s (at least 3 readings) before the robot moves again. This keeps it from inching forward and stopping over and over at the threshold.
- **Range status:** the sensor's status code is read directly from its result registers. That's how it tells "no target, lane is open" apart from a bad reading. Unexplained readings never let the robot drive, and if they last longer than 1 s, a `sensor_fault` is raised.

### `vision.py`
Captures frames from the Pi camera (IMX219) and runs both detectors. Frames are captured in the sensor's full field-of-view mode and scaled down to 640×480, so the robot sees the whole scene instead of a cropped, zoomed-in view.

If both detectors fire on the same spot, it's treated as a stop sign, not a red light. Each detection is also tagged LEFT, CENTER or RIGHT for navigation.

## Hardware

- Raspberry Pi with the Pi Camera (IMX219 sensor), mounted upside down and corrected in software
- VL53L0X time-of-flight distance sensor on I2C bus 1

## Running

```bash
pip install -r requirements.txt     # Picamera2 comes with Raspberry Pi OS

python vision.py        # print stop sign / traffic light detections live
python tof_sensor.py    # print distance readings and the resulting action
```

From the navigation code:

```python
from vision import read_vision
from tof_sensor import read_tof

vision = read_vision()
tof = read_tof()

must_stop = tof["obstacle"] or vision["stop_sign"] or vision["red_light"] or vision["yellow_light"]
speed = 0 if must_stop else base_speed * tof["speed_scale"]
```

## Testing

The detectors were tuned and checked on the robot by measuring detection accuracy at different distances and driving speeds. The thresholds at the top of each file are the result of that tuning.

## Team

This was a team senior design project. This repository contains the perception modules. The robot's chassis, motor control and navigation logic were part of the wider team effort.
