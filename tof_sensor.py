"""
Forward obstacle sensing with a VL53L0X time-of-flight sensor.

Each reading is turned into three things navigation can act on:
obstacle (stop), slow_down with a speed_scale, and sensor_fault.

Two details make this more than "stop if distance < X":

  * Range status. An open lane often returns no target at all. The
    sensor's status code is what tells "nothing there" apart from "bad
    reading", so this reads the result registers directly instead of
    using the library's range property, which drops the status.

  * Hysteresis. The robot stops at 25 cm but won't drive again until the
    path reads clear past 30 cm for 0.75 s over at least 3 readings. That
    stops it from creeping forward and stopping again over and over at
    the threshold.

Run this file on its own to watch live readings.
"""

import time


# ------------------------------------------------------------
# Sensor
# ------------------------------------------------------------

# VL53L0X on the Pi's I2C bus 1 at its default address
TOF_I2C_BUS = 1
TOF_ADDRESS = 0x29

# About 30 readings per second. One reading blocks for at most
# MEASUREMENT_TIMEOUT, so a stuck sensor can't freeze the control loop.
TIMING_BUDGET_US = 33000
MEASUREMENT_TIMEOUT = 0.20


# ------------------------------------------------------------
# Distance thresholds
# ------------------------------------------------------------

HOLD_MM = 250           # Stop at or under 25 cm
RESUME_MM = 300         # Only clear again past 30 cm
SLOW_MM = 450           # Ramp speed down between 25 and 45 cm
MAX_VALID_MM = 2000     # Past 2 m counts as an open lane

MIN_SPEED_SCALE = 0.40  # Slowest speed inside the slow-down zone


# ------------------------------------------------------------
# Resuming after an obstacle
# ------------------------------------------------------------

# The path has to read clear for this long, over at least this many
# readings, before the robot drives again.
CLEAR_SECONDS = 0.75
CLEAR_MIN_READINGS = 3

# If readings stop arriving for longer than this, the clear count starts
# over, since a few stale readings shouldn't count as "clear for 0.75 s".
CLEAR_MAX_GAP = 0.15

# Readings the sensor can't explain for this long are reported as a fault.
UNKNOWN_FAULT_SECONDS = 1.0


# ------------------------------------------------------------
# VL53L0X range status codes
# ------------------------------------------------------------

# Valid measurement
RANGE_COMPLETE = 11

# No target in range. Down an open lane this is the normal reading,
# not an error: 4 = no target, 6 and 9 = phase checks, 14 = below threshold.
NO_TARGET_STATUSES = {4, 6, 9, 14}

# Something is inside the sensor's minimum range
TOO_CLOSE_STATUSES = {8, 10}


tof_i2c = None
tof_sensor = None

# Hold / resume state, kept between readings. The robot starts in the
# holding state and has to see a clear path before it moves.
tof_holding = True
tof_clear_since = None
tof_clear_count = 0
tof_unknown_since = None
tof_last_time = None


def setup_tof():
    """Start the sensor. Safe to call more than once."""
    global tof_i2c, tof_sensor

    if tof_sensor is not None:
        return

    # Imported here so the rest of the module (classification and the
    # hold logic) can be tested on a PC without the hardware libraries.
    # On the Pi:
    #   pip install adafruit-circuitpython-vl53l0x adafruit-extended-bus
    import adafruit_vl53l0x
    from adafruit_extended_bus import ExtendedI2C

    tof_i2c = ExtendedI2C(TOF_I2C_BUS)

    try:
        tof_sensor = adafruit_vl53l0x.VL53L0X(
            tof_i2c,
            address=TOF_ADDRESS,
            io_timeout_s=MEASUREMENT_TIMEOUT
        )

        # Stop any continuous ranging left over from a previous run, then
        # throw away the single reading that stop_continuous() kicks off.
        tof_sensor.stop_continuous()
        tof_sensor.read_range()

        tof_sensor.measurement_timing_budget = TIMING_BUDGET_US

    except BaseException:
        # Don't leave the I2C bus open if setup fails partway.
        stop_tof()
        raise


def read_distance():
    """
    Take one reading and return (distance_mm, status).

    This uses the driver's internal helpers to read the result registers
    directly. That's the only way to get the range status along with the
    distance.
    """
    # Clear the interrupt / data-ready flag first, so a reading left over
    # from before can't be returned as a new one.
    tof_sensor._write_u8(0x0B, 1)
    tof_sensor._data_ready = False

    started = time.monotonic()
    tof_sensor.do_range_measurement()

    while not tof_sensor.data_ready:
        if time.monotonic() - started >= MEASUREMENT_TIMEOUT:
            raise TimeoutError("VL53L0X reading timed out")
        time.sleep(0.002)

    # Read the 12-byte result block starting at register 0x14
    result = bytearray(12)

    with tof_sensor._device as device:
        device.write(bytes((0x14,)))
        device.readinto(result)

    tof_sensor._write_u8(0x0B, 1)
    tof_sensor._data_ready = False

    # Range status is bits 6:3 of the first byte. Distance is bytes 10-11,
    # big-endian, in mm.
    status = (result[0] & 0x78) >> 3
    distance_mm = (result[10] << 8) | result[11]

    return distance_mm, status


def classify_reading(distance_mm, status):
    """Sort a raw reading into RANGE, CLEAR, TOO_CLOSE or UNKNOWN."""
    if status == RANGE_COMPLETE:
        if 0 < distance_mm <= MAX_VALID_MM:
            return "RANGE"

        if distance_mm > MAX_VALID_MM:
            return "CLEAR"

        # A "complete" reading of 0 mm isn't trustworthy.
        return "UNKNOWN"

    if status in NO_TARGET_STATUSES:
        return "CLEAR"

    if status in TOO_CLOSE_STATUSES:
        return "TOO_CLOSE"

    return "UNKNOWN"


def reset_tof_state():
    """Go back to the holding state, as if an obstacle was just seen."""
    global tof_holding, tof_clear_since, tof_clear_count
    global tof_unknown_since, tof_last_time

    tof_holding = True
    tof_clear_since = None
    tof_clear_count = 0
    tof_unknown_since = None
    tof_last_time = None


def get_tof_data(distance_mm, status, now=None):
    """
    Turn one reading into what navigation should do.

    Navigation combines this with read_vision(). It stops if obstacle is
    True or vision sees a red light, yellow light or stop sign. Otherwise
    it multiplies drive speed by speed_scale.

    now can be passed in to test the timing logic without real hardware.
    """
    global tof_holding, tof_clear_since, tof_clear_count
    global tof_unknown_since, tof_last_time

    if now is None:
        now = time.monotonic()

    reading = classify_reading(distance_mm, status)

    if tof_last_time is not None and now - tof_last_time > CLEAR_MAX_GAP:
        tof_clear_since = None
        tof_clear_count = 0

    tof_last_time = now

    # Start from the safe answer (stopped) and only loosen it below.
    tof_data = {
        "distance_mm": distance_mm,
        "distance_cm": None,
        "status": status,
        "reading": reading,

        "obstacle": True,
        "slow_down": False,
        "speed_scale": 0.0,

        "sensor_fault": False
    }

    # Never drive on a reading the sensor can't explain. If it keeps
    # happening, flag a fault so navigation knows the sensor is the problem.
    if reading == "UNKNOWN":
        tof_holding = True
        tof_clear_since = None
        tof_clear_count = 0

        if tof_unknown_since is None:
            tof_unknown_since = now

        if now - tof_unknown_since >= UNKNOWN_FAULT_SECONDS:
            tof_data["sensor_fault"] = True

        return tof_data

    tof_unknown_since = None

    # Turn the reading into one distance: no target means infinitely far,
    # and "too close to measure" means zero.
    if reading == "RANGE":
        distance = distance_mm
        tof_data["distance_cm"] = distance_mm / 10

    elif reading == "TOO_CLOSE":
        distance = 0

    else:
        distance = float("inf")

    if distance <= HOLD_MM:
        tof_holding = True

    # While holding, count consecutive clear readings past RESUME_MM.
    # Any reading inside RESUME_MM restarts the count.
    if tof_holding:
        if distance > RESUME_MM:
            if tof_clear_since is None:
                tof_clear_since = now

            tof_clear_count += 1

            if (
                tof_clear_count >= CLEAR_MIN_READINGS
                and now - tof_clear_since >= CLEAR_SECONDS
            ):
                tof_holding = False

        else:
            tof_clear_since = None
            tof_clear_count = 0

    if tof_holding:
        return tof_data

    # Clear to drive. Inside SLOW_MM, scale speed linearly from
    # MIN_SPEED_SCALE at HOLD_MM up to full speed at SLOW_MM.
    tof_data["obstacle"] = False

    if distance < SLOW_MM:
        tof_data["slow_down"] = True

        tof_data["speed_scale"] = (
            MIN_SPEED_SCALE
            + (1 - MIN_SPEED_SCALE)
            * (distance - HOLD_MM) / (SLOW_MM - HOLD_MM)
        )

    else:
        tof_data["speed_scale"] = 1.0

    return tof_data


def read_tof():
    """Take one reading and return the full result. This is the only call navigation needs."""
    setup_tof()

    distance_mm, status = read_distance()

    return get_tof_data(distance_mm, status)


def print_tof_data(tof_data):
    """Print one reading and the resulting action, for bench testing."""
    if tof_data["reading"] == "RANGE":
        distance = f'{tof_data["distance_cm"]:.1f} cm'

    elif tof_data["reading"] == "CLEAR":
        distance = "no target in range"

    elif tof_data["reading"] == "TOO_CLOSE":
        distance = "too close to measure"

    else:
        distance = "unknown reading"

    if tof_data["sensor_fault"]:
        action = "SENSOR FAULT"

    elif tof_data["obstacle"]:
        action = "OBSTACLE = 1"

    elif tof_data["slow_down"]:
        action = f'SLOW = {tof_data["speed_scale"]:.2f}'

    else:
        action = "CLEAR"

    print(
        f'{action} | '
        f'Distance = {distance} | '
        f'Status = {tof_data["status"]}'
    )


def stop_tof():
    """Release the I2C bus and reset the hold state."""
    global tof_i2c, tof_sensor

    if tof_i2c is not None:
        tof_i2c.deinit()

    tof_i2c = None
    tof_sensor = None

    reset_tof_state()


def main():
    """Bench test: print readings continuously until stopped."""
    setup_tof()

    print("ToF started. Put a box in front of it, then take it away.")

    try:
        while True:
            tof_data = read_tof()
            print_tof_data(tof_data)
            time.sleep(0.05)

    finally:
        stop_tof()


if __name__ == "__main__":
    main()
