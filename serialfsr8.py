#!/usr/bin/env python3
"""
Read one serial line per sample: 8 comma-separated values (FSR / ADC counts).
Append timestamp + values to CSV and print each row. As fast as the port delivers data.

  python3 serialfsr8.py --port /dev/tty.GaitSenseESP3214
  python3 serialfsr8.py --port COM3 --out mylog.csv --duration 30
"""
import argparse
import csv
import time

import serial

NUM_SENSORS = 8
BAUD_RATE = 115200


def main():
    ap = argparse.ArgumentParser(description="Log 8 FSR values + timestamp over serial.")
    ap.add_argument("--port", required=True, help="Serial port (e.g. /dev/tty... or COM3)")
    ap.add_argument(
        "--out",
        default=None,
        help="Output CSV (default: fsr8_<unix_time>.csv)",
    )
    ap.add_argument("--baud", type=int, default=BAUD_RATE)
    ap.add_argument(
        "--duration",
        type=float,
        default=None,
        metavar="SEC",
        help="Stop after this many seconds (default: run until Ctrl+C)",
    )
    args = ap.parse_args()
    if args.duration is not None and args.duration <= 0:
        ap.error("--duration must be positive")

    out_path = args.out or f"fsr8_{int(time.time())}.csv"
    fieldnames = ["timestamp_unix"] + [f"s{i}" for i in range(NUM_SENSORS)]

    # With --duration, use a short read timeout so we can exit on time between packets.
    read_timeout = 0.15 if args.duration is not None else None
    ser = serial.Serial(args.port, args.baud, timeout=read_timeout)
    if args.duration is not None:
        print(
            f"Reading {args.port} @ {args.baud} → {out_path} for {args.duration} s",
            flush=True,
        )
    else:
        print(f"Reading {args.port} @ {args.baud} → {out_path} (Ctrl+C to stop)", flush=True)

    t0 = time.perf_counter()

    try:
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            f.flush()

            while args.duration is None or (time.perf_counter() - t0 < args.duration):
                line = ser.readline().decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) != NUM_SENSORS:
                    continue
                try:
                    vals = [float(p.strip()) for p in parts]
                except ValueError:
                    continue

                ts = time.time()
                row = {"timestamp_unix": ts, **{f"s{i}": vals[i] for i in range(NUM_SENSORS)}}
                w.writerow(row)
                f.flush()

                print(f"{ts:.6f}  " + "  ".join(f"{v:8.2f}" for v in vals), flush=True)

            if args.duration is not None:
                print(f"Finished after {args.duration} s.", flush=True)

    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        ser.close()


if __name__ == "__main__":
    main()
