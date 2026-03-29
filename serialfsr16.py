import datetime
import serial
import time
import csv

data = []

# ----------- Constants -----------
V_IN = 3.3
R_FIXED = 10000.0
SERIAL_PORTS = ['/dev/tty.GaitSenseESP3215', '/dev/tty.GaitSenseESP3214']   # LEFT, RIGHT
BAUD_RATE = 115200
NUM_SENSORS = 8
TARGET_DT = 0.01
MAX_TIME = 120.1715
PRINT_INTERVAL = 0.5
last_print_time = 0.0

# ----------- Per-foot sort order -----------
SORT_ORDER_LEFT  = [4, 7, 5, 6, 2, 1, 3, 0]
SORT_ORDER_RIGHT = [4, 5, 7, 2, 6, 3, 1, 0]  # change if wiring differs

# ----------- Conversion Functions -----------


def analog_to_resistance(analog_val):
    if analog_val <= 0:
        return float('inf')
    v_out = analog_val * V_IN / 4095.0
    return R_FIXED * (V_IN / v_out - 1)


def resistance_to_force(resistance):
    if resistance <= 0 or resistance == float('inf'):
        return 0.0
    conductance = 1.0 / (resistance / 1000.0)
    slope = (50 - 10) / (0.25 - 0.05)
    intercept = 10 - slope * 0.05
    return max(0, slope * conductance + intercept) * 9.81

# ----------- Main Program -----------

# time + 16 sensors + 2 sums
data.append([0.0] + [0.0] * (NUM_SENSORS * 2 + 2))

try:
    ser_left  = serial.Serial(SERIAL_PORTS[0], BAUD_RATE)
    ser_right = serial.Serial(SERIAL_PORTS[1], BAUD_RATE)
    print(f"Connected to {SERIAL_PORTS} at {BAUD_RATE} baud.")
    time.sleep(2)

    last_loop = time.perf_counter()
    current_time = 0.0

    while current_time <= MAX_TIME:
        loop_start = time.perf_counter()

        line_left  = ser_left.readline().decode('utf-8').strip()
        line_right = ser_right.readline().decode('utf-8').strip()

        values_left  = line_left.split(",")
        values_right = line_right.split(",")

        now = time.perf_counter()
        dt = max(TARGET_DT, now - last_loop)
        last_loop = now
        current_time += dt

        if (
            len(values_left) == NUM_SENSORS and all(v.isdigit() for v in values_left) and
            len(values_right) == NUM_SENSORS and all(v.isdigit() for v in values_right)
        ):
            forces_left = [
                resistance_to_force(analog_to_resistance(int(v)))
                for v in values_left
            ]
            forces_right = [
                resistance_to_force(analog_to_resistance(int(v)))
                for v in values_right
            ]

            # ----------- Per-foot sorting -----------
            left_sorted  = [forces_left[i]  for i in SORT_ORDER_LEFT]
            right_sorted = [forces_right[i] for i in SORT_ORDER_RIGHT]

            sum_left = sum(left_sorted)
            sum_right = sum(right_sorted)

            if current_time - last_print_time >= PRINT_INTERVAL:
                line = (
                    f"t={current_time:6.2f}s | " +
                    " ".join(
                        f"L{i}:{left_sorted[j]:6.1f}"
                        for j, i in enumerate(SORT_ORDER_LEFT)
                    ) +
                    f" | ΣL:{sum_left:7.1f} || " +
                    " ".join(
                        f"R{i}:{right_sorted[j]:6.1f}"
                        for j, i in enumerate(SORT_ORDER_RIGHT)
                    ) +
                    f" | ΣR:{sum_right:7.1f}"
                )
                print("\r" + line.ljust(240), end="", flush=True)
                last_print_time = current_time

            data.append(
                [current_time] +
                left_sorted +
                right_sorted +
                [sum_left, sum_right]
            )

        else:
            print(f"Ignored: {line_left} | {line_right}")

        loop_time = time.perf_counter() - loop_start
        if loop_time < TARGET_DT:
            time.sleep(TARGET_DT - loop_time)

except serial.SerialException as e:
    print(f"Serial error: {e}")

except KeyboardInterrupt:
    print("\nInterrupted by user.")

finally:
    for ser in (locals().get('ser_left'), locals().get('ser_right')):
        if ser and ser.is_open:
            ser.close()

    print("Serial connections closed.")

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    file_path = (
        fr"WALK_{timestamp}.csv"
    )

    with open(file_path, "w", newline="") as file:
        csv.writer(file).writerows(data)

    print("Saved CSV with", len(data), "rows")
