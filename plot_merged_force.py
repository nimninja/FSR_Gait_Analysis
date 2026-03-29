#!/usr/bin/env python3
"""
Plot left/right total force vs time from:

  • serialfstboth merged CSV: timestamp_unix + s0..s15 (raw ADC counts → converted to N here)
  • newstmain per-foot CSV: timestamp_unix + s0..s7 (forces already in N) — use --left / --right
  • newstmain gait raw/filtered .txt: tab-separated, no header, 19 cols
    (timestamp, L0..L7, R0..R7, sum_left, sum_right) — use --tab

  python3 plot_merged_force.py merged.csv
  python3 plot_merged_force.py --left gait_left_123.csv --right gait_right_123.csv
  python3 plot_merged_force.py --tab gait_raw_123.txt
  python3 plot_merged_force.py single_foot.csv   # 8-channel newstmain CSV, one trace
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Match serialfsr16 / serialfstboth merged (ADC → N)
V_IN = 3.3
R_FIXED = 10000.0
ADC_MAX = 4095.0


def _totals_from_adc_16(v_block):
    """v_block (n, 16) ADC counts → left/right total force (N)."""

    def forces_from_adcs(adcs):
        adcs = np.asarray(adcs, dtype=np.float64)
        r = np.full_like(adcs, np.inf, dtype=np.float64)
        pos = adcs > 0
        v_out = np.zeros_like(adcs)
        v_out[pos] = adcs[pos] * V_IN / ADC_MAX
        r[pos] = R_FIXED * (V_IN / v_out[pos] - 1.0)
        f = np.zeros_like(adcs)
        ok = np.isfinite(r) & (r > 0)
        if np.any(ok):
            conductance = 1.0 / (r[ok] / 1000.0)
            slope = (50 - 10) / (0.25 - 0.05)
            intercept = 10 - slope * 0.05
            f[ok] = np.maximum(0.0, slope * conductance + intercept) * 9.81
        return f

    fl = forces_from_adcs(v_block[:, :8])
    fr = forces_from_adcs(v_block[:, 8:16])
    return fl.sum(axis=1), fr.sum(axis=1)


def load_serialfstboth_merged(path: Path):
    rows = []
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        r = csv.DictReader(f)
        if not r.fieldnames:
            raise ValueError("empty or missing header")
        need = ["timestamp_unix"] + [f"s{i}" for i in range(16)]
        for c in need:
            if c not in r.fieldnames:
                raise ValueError(
                    f"expected column {c!r} (merged CSV from serialfstboth --merge-out)"
                )
        for row in r:
            t = float(row["timestamp_unix"])
            vals = [float(row[f"s{i}"]) for i in range(16)]
            rows.append((t, vals))
    if not rows:
        raise ValueError("no data rows")
    rows.sort(key=lambda x: x[0])
    t = np.array([x[0] for x in rows], dtype=np.float64)
    v = np.array([x[1] for x in rows], dtype=np.float64)
    left_f, right_f = _totals_from_adc_16(v)
    return [("Left total (N)", t, left_f), ("Right total (N)", t, right_f)]


def load_newstmain_foot_csv(path: Path):
    """timestamp_unix + s0..s7, values already force (N)."""
    rows = []
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        r = csv.DictReader(f)
        if not r.fieldnames or "timestamp_unix" not in r.fieldnames:
            raise ValueError(f"{path}: expected CSV header with timestamp_unix")
        for i in range(8):
            if f"s{i}" not in r.fieldnames:
                raise ValueError(f"{path}: expected s0..s7 (newstmain per-foot export)")
        for row in r:
            t = float(row["timestamp_unix"])
            vals = [float(row[f"s{i}"]) for i in range(8)]
            rows.append((t, vals))
    if not rows:
        raise ValueError("no data rows")
    rows.sort(key=lambda x: x[0])
    t = np.array([x[0] for x in rows], dtype=np.float64)
    v = np.array([x[1] for x in rows], dtype=np.float64)
    total = v.sum(axis=1)
    return t, total


def load_newstmain_tab(path: Path):
    """gait_raw / gait_filtered from newstmain: tab, no header, 19 columns."""
    arr = np.loadtxt(path, delimiter="\t")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < 19:
        raise ValueError(
            f"{path}: expected ≥19 tab columns (newstmain merged .txt), got {arr.shape[1]}"
        )
    t = arr[:, 0]
    left_f = arr[:, 17]
    right_f = arr[:, 18]
    return [("Left total (N)", t, left_f), ("Right total (N)", t, right_f)]


def sniff_csv_kind(path: Path) -> str:
    with path.open(encoding="utf-8", errors="replace") as f:
        line = f.readline()
    if not line.strip():
        raise ValueError("empty file")
    if "\t" in line and "timestamp_unix" not in line:
        parts = line.split("\t")
        if len(parts) >= 19:
            try:
                float(parts[0].strip())
                return "newstmain-tab"
            except ValueError:
                pass
    reader = csv.reader([line])
    row = next(reader)
    fields = [c.strip().lstrip("\ufeff") for c in row]
    if "timestamp_unix" not in fields:
        raise ValueError(
            f"unknown CSV format (first line): expected timestamp_unix or newstmain tab file; use --tab"
        )
    has_s = [f"s{i}" in fields for i in range(16)]
    if all(has_s):
        return "merged-adc-16"
    if all(has_s[:8]) and not any(has_s[8:]):
        return "newstmain-foot-8"
    raise ValueError(
        f"unknown CSV columns: need s0..s15 (merged) or s0..s7 (per-foot), got {fields[:12]}..."
    )


def load_auto(path: Path):
    kind = sniff_csv_kind(path)
    if kind == "newstmain-tab":
        return load_newstmain_tab(path)
    if kind == "merged-adc-16":
        return load_serialfstboth_merged(path)
    if kind == "newstmain-foot-8":
        t, y = load_newstmain_foot_csv(path)
        return [("Total force (N)", t, y)]
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser(
        description="Plot total force vs time from merged ADC CSV, newstmain foot CSV(s), or newstmain tab .txt."
    )
    ap.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=None,
        help="Single file: auto-detect (merged s0–s15, 8-ch foot CSV, or tab .txt)",
    )
    ap.add_argument("--left", type=Path, default=None, help="newstmain left foot CSV (s0–s7, N)")
    ap.add_argument("--right", type=Path, default=None, help="newstmain right foot CSV")
    ap.add_argument(
        "--tab",
        type=Path,
        default=None,
        help="newstmain gait_raw / gait_filtered .txt (tab, no header)",
    )
    ap.add_argument("-o", "--out", type=Path, default=None, help="Save figure (PNG/SVG/…)")
    ap.add_argument(
        "--absolute-time",
        action="store_true",
        help="Use raw time column on x-axis (unix for CSV; seconds for tab)",
    )
    args = ap.parse_args()

    series = None
    title_parts = []

    if args.tab is not None:
        series = load_newstmain_tab(args.tab)
        title_parts.append(args.tab.name)
    elif args.left is not None or args.right is not None:
        if args.left is None or args.right is None:
            ap.error("Both --left and --right are required together.")
        tl, yl = load_newstmain_foot_csv(args.left)
        tr, yr = load_newstmain_foot_csv(args.right)
        series = [
            ("Left total (N)", tl, yl),
            ("Right total (N)", tr, yr),
        ]
        title_parts.append(f"{args.left.name} + {args.right.name}")
    elif args.input is not None:
        series = load_auto(args.input)
        title_parts.append(args.input.name)
    else:
        ap.error("Provide a file path, or --tab, or --left and --right.")

    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    colors = ["C0", "C1", "C2"]
    for i, (label, t, y) in enumerate(series):
        if args.absolute_time:
            x = t
            xlab = "Time (raw)"
        else:
            x = t - t[0]
            xlab = "Time (s from start of series)"
        ax.plot(x, y, label=label, color=colors[i % len(colors)], linewidth=1.0)

    ax.set_xlabel(xlab)
    ax.set_ylabel("Force (N)")
    ax.set_title(" · ".join(title_parts))
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    if args.out:
        fig.savefig(args.out, dpi=150)
        print(f"Saved {args.out}", flush=True)
    plt.show()


if __name__ == "__main__":
    main()
