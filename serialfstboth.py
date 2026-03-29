#!/usr/bin/env python3
"""
Two feet, two serial ports: each foot is read in its own thread (async vs the other foot).
Same CSV row format as serialfsr8.py (timestamp_unix + s0..s7), one file per foot.

Live status prints on one line (refreshed with \\r), not a scrolling log.

  python3 serialfstboth.py --port-left /dev/tty.LEFT --port-right /dev/tty.RIGHT
  python3 serialfstboth.py --port-left COM8 --port-right COM9 --duration 30

Stop: Ctrl+C, or --duration (closes ports so blocked readline() returns).

If only one foot logs data, check stderr for open errors; try --open-delay 0.5 (Bluetooth).

After capture, optional merge: --merge-out writes one CSV at 100 Hz (see --merge-dt): timestamp_unix
plus s0..s15 (left s0–s7, then right s0–s7), linear interpolation on each foot.
"""
import argparse
import csv
import sys
import threading
import time
from pathlib import Path

import numpy as np
import serial

NUM_SENSORS = 8
BAUD_RATE = 115200
MERGE_DT_DEFAULT = 0.01  # 100 Hz merged grid


class _SerialBag:
    """So the main thread can close both ports and unblock worker readline()."""

    def __init__(self):
        self._lock = threading.Lock()
        self._ports = []

    def add(self, ser):
        with self._lock:
            self._ports.append(ser)

    def close_all(self):
        with self._lock:
            for s in self._ports:
                try:
                    if s.is_open:
                        s.close()
                except Exception:
                    pass


def _merge_load_foot(path: Path):
    """Return (t, V): t (n,), V (n, 8). Duplicate timestamps averaged."""
    rows = []
    with path.open(newline="") as f:
        r = csv.DictReader(f)
        if not r.fieldnames or "timestamp_unix" not in r.fieldnames:
            raise ValueError(f"{path}: missing timestamp_unix header")
        for fn in [f"s{i}" for i in range(NUM_SENSORS)]:
            if fn not in r.fieldnames:
                raise ValueError(f"{path}: missing column {fn}")
        for row in r:
            try:
                t = float(row["timestamp_unix"])
                v = [float(row[f"s{i}"]) for i in range(NUM_SENSORS)]
            except (KeyError, ValueError) as e:
                raise ValueError(f"{path}: bad row {row!r}") from e
            rows.append((t, np.array(v, dtype=np.float64)))

    if not rows:
        raise ValueError(f"{path}: no data rows")

    rows.sort(key=lambda x: x[0])
    merged_t = []
    merged_v = []
    t_cur, v_sum, count = rows[0][0], rows[0][1].copy(), 1
    for t, v in rows[1:]:
        if abs(t - t_cur) < 1e-12:
            v_sum += v
            count += 1
        else:
            merged_t.append(t_cur)
            merged_v.append(v_sum / count)
            t_cur, v_sum, count = t, v.copy(), 1
    merged_t.append(t_cur)
    merged_v.append(v_sum / count)

    return np.array(merged_t, dtype=np.float64), np.vstack(merged_v)


def _merge_interp_foot(t_src, v_src, t_grid):
    out = np.empty((len(t_grid), NUM_SENSORS), dtype=np.float64)
    for c in range(NUM_SENSORS):
        out[:, c] = np.interp(t_grid, t_src, v_src[:, c])
    return out


def merge_dual_csv(left_path: str, right_path: str, out_path: str, dt: float = MERGE_DT_DEFAULT) -> int:
    """Merge two per-foot CSVs onto a uniform time grid; return row count."""
    pl, pr, po = Path(left_path), Path(right_path), Path(out_path)
    t_l, v_l = _merge_load_foot(pl)
    t_r, v_r = _merge_load_foot(pr)

    t0 = min(float(t_l[0]), float(t_r[0]))
    t1 = max(float(t_l[-1]), float(t_r[-1]))
    duration = t1 - t0
    if duration < 0:
        raise ValueError("invalid time range")

    n = max(1, int(round(duration / dt)))
    t_grid = t0 + dt * np.arange(n, dtype=np.float64)

    left_i = _merge_interp_foot(t_l, v_l, t_grid)
    right_i = _merge_interp_foot(t_r, v_r, t_grid)
    merged = np.hstack([left_i, right_i])

    fieldnames = ["timestamp_unix"] + [f"s{i}" for i in range(NUM_SENSORS * 2)]
    po.parent.mkdir(parents=True, exist_ok=True)
    with po.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i in range(n):
            row = {"timestamp_unix": float(t_grid[i])}
            for j in range(NUM_SENSORS * 2):
                row[f"s{j}"] = float(merged[i, j])
            w.writerow(row)
    return n


def _parse_eight_floats(line: str):
    """Accept lines with trailing commas or extra fields; use first 8 numbers."""
    parts = [p.strip() for p in line.split(",") if p.strip() != ""]
    if len(parts) < NUM_SENSORS:
        return None
    try:
        return [float(parts[i]) for i in range(NUM_SENSORS)]
    except ValueError:
        return None


def _format_foot(label: str, data):
    if data is None:
        return f"{label}: (no data)"
    ts, vals = data
    s = " ".join(f"{v:7.1f}" for v in vals)
    return f"{label}: {s}"


def _render_status(last: dict, lock: threading.Lock):
    with lock:
        L = last.get("L")
        R = last.get("R")
    line = _format_foot("L", L) + "  |  " + _format_foot("R", R)
    sys.stdout.write("\r" + line + "\033[K")
    sys.stdout.flush()


def _foot_worker(port, out_path, label, baud, stop_event, serial_bag, state_lock, last_sample):
    fieldnames = ["timestamp_unix"] + [f"s{i}" for i in range(NUM_SENSORS)]
    try:
        ser = serial.Serial(port, baud, timeout=None)
    except Exception as e:
        print(f"[{label}] Failed to open {port!r}: {e}", file=sys.stderr, flush=True)
        return

    serial_bag.add(ser)

    try:
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            f.flush()

            while not stop_event.is_set():
                try:
                    raw = ser.readline()
                except serial.SerialException:
                    break
                if stop_event.is_set():
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                vals = _parse_eight_floats(line)
                if vals is None:
                    continue

                ts = time.time()
                row = {"timestamp_unix": ts, **{f"s{i}": vals[i] for i in range(NUM_SENSORS)}}
                with state_lock:
                    last_sample[label] = (ts, tuple(vals))
                w.writerow(row)
                f.flush()
    except Exception as e:
        print(f"[{label}] Reader stopped: {e}", file=sys.stderr, flush=True)
    finally:
        try:
            if ser.is_open:
                ser.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description="Log both feet to two CSV files (one thread per port).")
    ap.add_argument("--port-left", required=True, help="Serial port for left foot")
    ap.add_argument("--port-right", required=True, help="Serial port for right foot")
    ap.add_argument("--out-left", default=None, help="Left CSV (default: fsr8_left_<time>.csv)")
    ap.add_argument("--out-right", default=None, help="Right CSV (default: fsr8_right_<time>.csv)")
    ap.add_argument("--baud", type=int, default=BAUD_RATE)
    ap.add_argument(
        "--duration",
        type=float,
        default=None,
        metavar="SEC",
        help="Stop after SEC seconds (default: run until Ctrl+C)",
    )
    ap.add_argument(
        "--open-delay",
        type=float,
        default=0.35,
        metavar="SEC",
        help="Delay before opening the right port (helps some Bluetooth stacks). Use 0 to open both at once.",
    )
    ap.add_argument(
        "--refresh",
        type=float,
        default=0.05,
        metavar="SEC",
        help="How often to redraw the status line (default: 0.05)",
    )
    ap.add_argument(
        "--merge-out",
        default=None,
        metavar="CSV",
        help="After capture, merge left+right CSVs to this path (100 Hz grid, s0–s7 left then s8–s15 right)",
    )
    ap.add_argument(
        "--merge-dt",
        type=float,
        default=MERGE_DT_DEFAULT,
        metavar="SEC",
        help=f"Merged sample spacing (default: {MERGE_DT_DEFAULT} = 100 Hz)",
    )
    args = ap.parse_args()
    if args.duration is not None and args.duration <= 0:
        ap.error("--duration must be positive")
    if args.open_delay < 0:
        ap.error("--open-delay cannot be negative")
    if args.refresh <= 0:
        ap.error("--refresh must be positive")
    if args.merge_dt <= 0:
        ap.error("--merge-dt must be positive")

    stamp = int(time.time())
    out_left = args.out_left or f"fsr8_left_{stamp}.csv"
    out_right = args.out_right or f"fsr8_right_{stamp}.csv"

    stop = threading.Event()
    bag = _SerialBag()
    state_lock = threading.Lock()
    last_sample = {"L": None, "R": None}

    def run_left():
        _foot_worker(args.port_left, out_left, "L", args.baud, stop, bag, state_lock, last_sample)

    def run_right():
        if args.open_delay > 0:
            time.sleep(args.open_delay)
        _foot_worker(args.port_right, out_right, "R", args.baud, stop, bag, state_lock, last_sample)

    t_left = threading.Thread(target=run_left, daemon=True)
    t_right = threading.Thread(target=run_right, daemon=True)

    print(
        f"Left  {args.port_left!r} → {out_left}\n"
        f"Right {args.port_right!r} → {out_right}\n"
        f"Baud {args.baud}  open-delay {args.open_delay}s  (Ctrl+C or --duration to stop)",
        flush=True,
    )
    if args.duration is not None:
        print(f"Duration {args.duration} s", flush=True)
    print("(live values on one line below)\n", flush=True)

    t_left.start()
    t_right.start()

    t0 = time.perf_counter()
    try:
        while True:
            if stop.is_set():
                break
            if args.duration is not None and (time.perf_counter() - t0) >= args.duration:
                break
            _render_status(last_sample, state_lock)
            time.sleep(args.refresh)
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        print("Stopping…", flush=True)
    finally:
        stop.set()
        bag.close_all()
        _render_status(last_sample, state_lock)
        sys.stdout.write("\n")
        t_left.join(timeout=3.0)
        t_right.join(timeout=3.0)
        if args.duration is not None:
            print(f"Finished after {args.duration} s.", flush=True)

        if args.merge_out:
            try:
                n = merge_dual_csv(out_left, out_right, args.merge_out, dt=args.merge_dt)
                span = (n - 1) * args.merge_dt
                print(
                    f"Merged → {args.merge_out}  ({n} rows, dt={args.merge_dt}s, span ≈ {span:.3f} s)",
                    flush=True,
                )
            except Exception as e:
                print(f"Merge failed: {e}", file=sys.stderr, flush=True)

        print("Done.", flush=True)


if __name__ == "__main__":
    main()
