"""
digital_twin.py - FSR-driven foot/ankle digital twin for GaitSense.

Physics-aware reconstruction from 16 FSR channels (8 per foot): calibrated GRF,
CoP kinematics, plantar load transfer, gait-phase detection, and ankle-foot
kinematics constrained by rocker mechanics — rendered as an interactive replay.

Measured (FSR): stance/swing, GRF (N, %BW), loading rate, CoP path & speed,
zone pressures, foot-strike pattern, asymmetry.
Inferred: swing trajectory (min-jerk), stride length (assumed), whole-body COM.
"""

from __future__ import annotations

import base64
import io
import json
import math

import numpy as np
from scipy.signal import savgol_filter

from twin_biomechanics import (
    DEFAULT_BODY_MASS_KG,
    PHASE_LABELS as _PHASE_LABELS,
    ZONE_NAMES as _ZONE_NAMES,
    build_foot_physics,
    calibrate_fsr_to_newtons,
    summarize_session_physics,
)

# --------------------------------------------------------------------------
# Geometry / shoe sizing
# --------------------------------------------------------------------------

SENSOR_XY_LEFT = [
    (-500, -800), (-700, -400), (-300, -400), (-700, 0),
    (-300, 0), (-700, 400), (-300, 400), (-500, 800),
]
SENSOR_XY_RIGHT = [
    (500, -800), (700, -400), (300, -400), (700, 0),
    (300, 0), (700, 400), (300, 400), (500, 800),
]

# US men's Brannock approx → foot length (mm). Default size 9 ≈ 260 mm.
US_MEN_LENGTH_MM = {
    5: 234, 5.5: 238, 6: 241, 6.5: 245, 7: 248, 7.5: 251,
    8: 254, 8.5: 257, 9: 260, 9.5: 264, 10: 267, 10.5: 270,
    11: 273, 11.5: 276, 12: 279, 13: 286, 14: 292,
}
DEFAULT_SHOE_US = 9.0
REF_FOOT_LENGTH_MM = 260.0   # length used when defining sensor unit mapping
SENSOR_SPAN_UNITS = 1600.0   # heel y=-800 .. toe y=+800

_LAT_IDX = [1, 3, 5]
_MED_IDX = [2, 4, 6]

PITCH_HEEL_STRIKE_DEG = 14.0
PITCH_TOE_OFF_DEG = 26.0
S_FLAT = 0.32
S_META = 0.60
ROLL_MAX_DEG = 6.0
SWING_LIFT_FRAC = 0.38       # of foot length
SWING_CLEARANCE_BUMP_DEG = 5.0
PIVOT_HEEL_FRAC = -0.42      # of half-length from origin
PIVOT_META_FRAC = 0.26

DEFAULT_STRIDE_M = 1.20
DEFAULT_OUT_FPS = 50
FOOT_LATERAL_OFFSET_FRAC = 0.25  # of foot length
TOE_OUT_DEG = 7.0

MIN_STANCE_S = 0.15
MIN_SWING_S = 0.12


class TwinError(ValueError):
    """Raised when a digital twin cannot be reconstructed from the data."""


def shoe_us_to_length_mm(shoe_us: float) -> float:
    """Interpolate US men's size → foot length in mm."""
    sizes = sorted(US_MEN_LENGTH_MM.keys())
    if shoe_us <= sizes[0]:
        return float(US_MEN_LENGTH_MM[sizes[0]])
    if shoe_us >= sizes[-1]:
        return float(US_MEN_LENGTH_MM[sizes[-1]])
    for a, b in zip(sizes, sizes[1:]):
        if a <= shoe_us <= b:
            t = (shoe_us - a) / (b - a)
            return US_MEN_LENGTH_MM[a] + t * (US_MEN_LENGTH_MM[b] - US_MEN_LENGTH_MM[a])
    return REF_FOOT_LENGTH_MM


def _local_sensor_mm(coords, center_x_units, unit_to_mm):
    return np.array(
        [((x - center_x_units) * unit_to_mm, y * unit_to_mm) for x, y in coords],
        dtype=float,
    )


# --------------------------------------------------------------------------
# Signal helpers
# --------------------------------------------------------------------------

def _intervals_from_bool(mask):
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    d = np.diff(m.astype(np.int8), prepend=0, append=0)
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def _detect_stance(f_tot, fps):
    n = len(f_tot)
    pos = f_tot[f_tot > 0]
    p95 = np.percentile(pos, 95) if pos.size else 0.0
    thr_hi = max(5.0, 0.12 * p95)
    thr_lo = 0.45 * thr_hi

    raw = np.zeros(n, dtype=bool)
    on = False
    for i in range(n):
        v = f_tot[i]
        if not on and v >= thr_hi:
            on = True
        elif on and v < thr_lo:
            on = False
        raw[i] = on

    iv = _intervals_from_bool(raw)
    min_swing = max(1, int(MIN_SWING_S * fps))
    merged = []
    for s, e in iv:
        if merged and s - merged[-1][1] < min_swing:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    min_stance = max(1, int(MIN_STANCE_S * fps))
    iv = [(s, e) for s, e in merged if e - s >= min_stance]

    stance = np.zeros(n, dtype=bool)
    for s, e in iv:
        stance[s:e] = True
    return stance, iv


def _detect_orientation(forces, intervals, ys_mm):
    deltas = []
    for s, e in intervals:
        seg = forces[s:e]
        w = seg.sum(axis=1)
        ok = w > 1e-6
        if ok.sum() < 6:
            continue
        copy = np.full(e - s, np.nan)
        copy[ok] = seg[ok] @ ys_mm / w[ok]
        k = max(2, int(0.15 * (e - s)))
        a = np.nanmean(copy[:k])
        b = np.nanmean(copy[-k:])
        if np.isfinite(a) and np.isfinite(b):
            deltas.append(b - a)
    if not deltas:
        return 1
    return 1 if np.median(deltas) >= 0 else -1


def _min_jerk(u):
    return u ** 3 * (10.0 - 15.0 * u + 6.0 * u ** 2)


def _smoothstep(u):
    return u * u * (3.0 - 2.0 * u)


def _odd_window(seconds, fps, n):
    w = int(round(seconds * fps))
    w = max(5, w | 1)
    if w >= n:
        w = max(3, (n - 1) | 1) if n > 3 else 0
    return w


def _cv_pct(arr):
    arr = np.asarray(arr, dtype=float)
    if arr.size < 2:
        return 0.0
    m = np.mean(arr)
    if m <= 1e-9:
        return 0.0
    return float(100.0 * np.std(arr, ddof=1) / m)


def _asym_pct(a, b):
    """|a-b|/(0.5*(a+b))*100 — classic bilateral asymmetry %."""
    if a is None or b is None:
        return None
    den = 0.5 * (a + b)
    if den <= 1e-9:
        return 0.0
    return float(abs(a - b) / den * 100.0)


# --------------------------------------------------------------------------
# Per-foot pose
# --------------------------------------------------------------------------

def _fill_swing_pitch(pitch, intervals, fps):
    """Interpolate pitch across swing phases (min-jerk blend between stances)."""
    n = len(pitch)
    if not intervals:
        return pitch
    out = pitch.copy()
    first_s, _ = intervals[0]
    out[:first_s] = out[first_s]
    for k in range(len(intervals) - 1):
        _, e = intervals[k]
        s_next, _ = intervals[k + 1]
        gap = s_next - e
        if gap <= 0:
            continue
        u = (np.arange(gap) + 0.5) / gap
        th_a, th_b = out[e - 1], out[s_next]
        h = _smoothstep(u)
        out[e:s_next] = (
            th_a + (th_b - th_a) * h
            + SWING_CLEARANCE_BUMP_DEG * np.sin(np.pi * u) ** 2
        )
    _, last_e = intervals[-1]
    if last_e < n:
        out[last_e:] = out[last_e - 1]
    w = _odd_window(0.18, fps, n)
    if w >= 5:
        out = savgol_filter(out, w, 2)
    return np.clip(out, -35.0, 20.0)


def _compute_swing_lift(n, intervals, fps, foot_len_mm):
    """Swing-foot clearance from min-jerk height profile between stances."""
    lift = np.zeros(n)
    swing_lift = SWING_LIFT_FRAC * foot_len_mm
    for k in range(len(intervals) - 1):
        _, e = intervals[k]
        s_next, _ = intervals[k + 1]
        gap = s_next - e
        if gap <= 0:
            continue
        u = (np.arange(gap) + 0.5) / gap
        lift[e:s_next] = swing_lift * np.sin(np.pi * u) ** 1.2
    return lift


def _assemble_foot_state(physics, stance, intervals, sensor_mm, fps, foot_len_mm):
    """Merge biomechanical state with swing-gap kinematic fill."""
    pitch = _fill_swing_pitch(physics["pitch"], intervals, fps)
    lift = _compute_swing_lift(len(stance), intervals, fps, foot_len_mm)
    return {
        "n": len(stance),
        "stance": stance,
        "intervals": intervals,
        "pitch": pitch,
        "roll": physics["roll"],
        "lift": lift,
        "pvz": physics["pvz"],
        "copx": physics["copx"],
        "copy": physics["copy"],
        "grf": physics["grf_n"],
        "sensors_mm": sensor_mm,
        "physics": physics,
    }


def _forward_positions(iv_left, iv_right, n, fps, step_mm):
    events = [(s, e, "L") for s, e in iv_left] + [(s, e, "R") for s, e in iv_right]
    events.sort(key=lambda ev: ev[0])
    planted = {"L": [], "R": []}
    for j, (s, e, foot) in enumerate(events):
        planted[foot].append((s, e, j * step_mm))

    fwd = {"L": np.zeros(n), "R": np.zeros(n)}
    for foot in ("L", "R"):
        plist = planted[foot]
        if not plist:
            continue
        arr = fwd[foot]
        arr[: plist[0][0]] = plist[0][2]
        for k, (s, e, pos) in enumerate(plist):
            arr[s:e] = pos
            if k + 1 < len(plist):
                s_next, _, pos_next = plist[k + 1]
                gap = s_next - e
                if gap > 0:
                    u = (np.arange(gap) + 0.5) / gap
                    arr[e:s_next] = pos + (pos_next - pos) * _min_jerk(u)
            else:
                arr[e:] = pos
    return fwd, len(events), events


def _phase_timings(iv, n, fps):
    """Per-stance durations + swing/stride times between consecutive plants."""
    stance_s = [(e - s) / fps for s, e in iv]
    swing_s = []
    stride_s = []
    for k in range(len(iv) - 1):
        swing_s.append((iv[k + 1][0] - iv[k][1]) / fps)
        stride_s.append((iv[k + 1][0] - iv[k][0]) / fps)
    # Trim start/stop outliers from stride series
    if len(stride_s) >= 4:
        med = float(np.median(stride_s))
        stride_s = [v for v in stride_s if v <= 2.5 * med]
    return stance_s, swing_s, stride_s


def _build_asymmetry(iv_l, iv_r, n, fps, events):
    st_l, sw_l, str_l = _phase_timings(iv_l, n, fps)
    st_r, sw_r, str_r = _phase_timings(iv_r, n, fps)

    # Step times = successive heel-strike intervals (any foot) — PD-relevant.
    # Drop start/stop outliers (>2.5× median) so standing lead-in does not
    # inflate CV (same idea as trimming gaitpdb / Hausdorff analyses).
    hs = sorted(s for s, _, _ in events)
    step_s = [(hs[i + 1] - hs[i]) / fps for i in range(len(hs) - 1)]
    if len(step_s) >= 4:
        med = float(np.median(step_s))
        step_s = [v for v in step_s if v <= 2.5 * med]

    mean_st_l = float(np.mean(st_l)) if st_l else None
    mean_st_r = float(np.mean(st_r)) if st_r else None
    mean_sw_l = float(np.mean(sw_l)) if sw_l else None
    mean_sw_r = float(np.mean(sw_r)) if sw_r else None

    return {
        "stance_l_s": round(mean_st_l, 3) if mean_st_l is not None else None,
        "stance_r_s": round(mean_st_r, 3) if mean_st_r is not None else None,
        "swing_l_s": round(mean_sw_l, 3) if mean_sw_l is not None else None,
        "swing_r_s": round(mean_sw_r, 3) if mean_sw_r is not None else None,
        "stance_asym_pct": round(_asym_pct(mean_st_l, mean_st_r), 1)
            if mean_st_l is not None and mean_st_r is not None else None,
        "swing_asym_pct": round(_asym_pct(mean_sw_l, mean_sw_r), 1)
            if mean_sw_l is not None and mean_sw_r is not None else None,
        "step_time_cv_pct": round(_cv_pct(step_s), 2),
        "stride_cv_l_pct": round(_cv_pct(str_l), 2),
        "stride_cv_r_pct": round(_cv_pct(str_r), 2),
        "n_steps": len(events),
        "n_stance_l": len(iv_l),
        "n_stance_r": len(iv_r),
    }


def _build_events(iv_l, iv_r, fps):
    """Heel-strike / toe-off event list for scrub ticks + step jumping."""
    out = []
    for s, e in iv_l:
        out.append({"t": round(s / fps, 3), "foot": "L", "kind": "HS", "i": int(s)})
        out.append({"t": round(e / fps, 3), "foot": "L", "kind": "TO", "i": int(e)})
    for s, e in iv_r:
        out.append({"t": round(s / fps, 3), "foot": "R", "kind": "HS", "i": int(s)})
        out.append({"t": round(e / fps, 3), "foot": "R", "kind": "TO", "i": int(e)})
    out.sort(key=lambda ev: ev["t"])
    # Number successive heel strikes as steps 1..N
    step_n = 0
    steps = []
    for ev in out:
        if ev["kind"] == "HS":
            step_n += 1
            ev["step"] = step_n
            steps.append({"t": ev["t"], "foot": ev["foot"], "step": step_n})
        else:
            ev["step"] = step_n
    return out, steps


def _butterfly_samples(pose, max_pts=400):
    """Downsampled stance COP in foot-local mm for the butterfly diagram."""
    stance = pose["stance"]
    cx, cy = pose["copx"], pose["copy"]
    idx = np.where(stance & np.isfinite(cx) & np.isfinite(cy))[0]
    if idx.size == 0:
        return [], []
    if idx.size > max_pts:
        idx = idx[:: max(1, idx.size // max_pts)]
    return (
        [round(float(cx[i]), 1) for i in idx],
        [round(float(cy[i]), 1) for i in idx],
    )


# Sensor index → plantar zone labels come from twin_biomechanics (_ZONE_NAMES).


def _detect_step_anomalies(steps, iv_l, iv_r, fps, FL, FR, asymmetry):
    """Flag abnormal heel-strike steps from measured timing and loading."""
    if not steps:
        return [], steps

    step_times = []
    for k in range(len(steps) - 1):
        step_times.append(steps[k + 1]["t"] - steps[k]["t"])
    med_st = float(np.median(step_times)) if step_times else 1.0

    def stance_dur(iv, step_idx_foot):
        foot = steps[step_idx_foot - 1]["foot"] if step_idx_foot > 0 else steps[0]["foot"]
        iv_use = iv_l if foot == "L" else iv_r
        if step_idx_foot - 1 < len(iv_use):
            s, e = iv_use[step_idx_foot - 1]
            return (e - s) / fps
        return None

    st_durs = []
    load_asym = []
    for k, st in enumerate(steps):
        idx = k
        iv_use = iv_l if st["foot"] == "L" else iv_r
        foot_steps = [i for i, s in enumerate(steps) if s["foot"] == st["foot"]]
        local_k = foot_steps.index(k) if k in foot_steps else 0
        if local_k < len(iv_use):
            s, e = iv_use[local_k]
            st_durs.append((e - s) / fps)
            l_sum = float(FL[s:e].sum()) if st["foot"] == "L" else float(FR[s:e].sum())
            o_sum = float(FR[s:e].sum()) if st["foot"] == "L" else float(FL[s:e].sum())
            den = l_sum + o_sum
            load_asym.append(abs(l_sum - o_sum) / den * 100 if den > 1 else 0)
        else:
            st_durs.append(med_st * 0.6)
            load_asym.append(0)

    med_sd = float(np.median(st_durs)) if st_durs else 0.6
    med_la = float(np.median(load_asym)) if load_asym else 5.0
    anomalies = []

    for k, st in enumerate(steps):
        reasons = []
        score = 0.0
        if k < len(step_times):
            dt_pct = (step_times[k] - med_st) / max(med_st, 0.1) * 100
            if abs(dt_pct) > 22:
                reasons.append(f"step time {dt_pct:+.0f}%")
                score += min(abs(dt_pct) / 40, 1.0)
        if k < len(st_durs) and med_sd > 0:
            sd_pct = (st_durs[k] - med_sd) / med_sd * 100
            if abs(sd_pct) > 18:
                reasons.append(f"stance {sd_pct:+.0f}%")
                score += min(abs(sd_pct) / 35, 0.8)
        if k < len(load_asym):
            la = load_asym[k]
            if la > max(med_la * 1.8, med_la + 12):
                reasons.append(f"load asym +{la - med_la:.0f}%")
                score += min((la - med_la) / 25, 0.9)
        if score >= 0.55:
            rec = {
                "step": st["step"],
                "t": st["t"],
                "foot": st["foot"],
                "score": round(float(score), 2),
                "reasons": reasons,
            }
            anomalies.append(rec)
            st["anomaly"] = True
            st["anomaly_score"] = rec["score"]
            st["anomaly_reasons"] = reasons
        else:
            st["anomaly"] = False

    return anomalies, steps


def _gait_stability_index(asymmetry, anomalies, n_steps):
    """Composite 0–100 Gait Stability Index from measured variability metrics."""
    score = 100.0
    stcv = asymmetry.get("step_time_cv_pct") or 0
    score -= min(stcv * 1.1, 32)
    sa = asymmetry.get("stance_asym_pct") or 0
    score -= min(sa * 2.2, 24)
    swa = asymmetry.get("swing_asym_pct") or 0
    score -= min(swa * 1.8, 14)
    scv = 0.5 * (asymmetry.get("stride_cv_l_pct") or 0) + 0.5 * (asymmetry.get("stride_cv_r_pct") or 0)
    score -= min(scv * 0.85, 14)
    if n_steps > 0:
        score -= min(len(anomalies) / n_steps * 55, 18)
    return {
        "index": int(np.clip(round(score), 0, 100)),
        "label": "Gait Stability Index",
        "note": "Research metric from measured variability; not a clinical diagnosis.",
    }


# --------------------------------------------------------------------------
# Walk reconstruction (public)
# --------------------------------------------------------------------------

def reconstruct_walk(
    df,
    out_fps=DEFAULT_OUT_FPS,
    stride_m=DEFAULT_STRIDE_M,
    shoe_us=DEFAULT_SHOE_US,
    body_mass_kg=DEFAULT_BODY_MASS_KG,
):
    """
    Build the digital-twin state timeline from a gait dataframe whose first
    17 positional columns are [time_s, L1..L8, R1..R8].
    """
    if df is None or df.shape[0] < 3 or df.shape[1] < 17:
        raise TwinError("need a dataframe with time + 16 force columns")

    X = df.iloc[:, :17].to_numpy(dtype=float)
    X = X[np.isfinite(X[:, 0])]
    if X.shape[0] < 3:
        raise TwinError("no valid timestamps")

    order = np.argsort(X[:, 0], kind="stable")
    X = X[order]
    keep = np.concatenate([[True], np.diff(X[:, 0]) > 1e-9])
    X = X[keep]

    t = X[:, 0] - X[0, 0]
    F = np.nan_to_num(np.clip(X[:, 1:17], 0.0, None))
    dur = float(t[-1])
    if dur < 1.0:
        raise TwinError("walk is shorter than 1 second")
    if not (F > 0).any():
        raise TwinError("all force channels are zero")

    foot_len = shoe_us_to_length_mm(float(shoe_us))
    unit_to_mm = foot_len / SENSOR_SPAN_UNITS
    half = foot_len / 2.0
    lat_off = FOOT_LATERAL_OFFSET_FRAC * foot_len
    local_l = _local_sensor_mm(SENSOR_XY_LEFT, -500, unit_to_mm)
    local_r = _local_sensor_mm(SENSOR_XY_RIGHT, 500, unit_to_mm)

    fps = int(out_fps)
    n = int(dur * fps) + 1
    tg = np.arange(n) / fps
    Fg = np.empty((n, 16))
    for j in range(16):
        Fg[:, j] = np.interp(tg, t, F[:, j])

    FL, FR = Fg[:, :8], Fg[:, 8:]
    FL_n, FR_n, fsr_scale = calibrate_fsr_to_newtons(FL, FR, float(body_mass_kg))

    stance_l, iv_l = _detect_stance(FL_n.sum(axis=1), fps)
    stance_r, iv_r = _detect_stance(FR_n.sum(axis=1), fps)
    o_l = _detect_orientation(FL_n, iv_l, local_l[:, 1])
    o_r = _detect_orientation(FR_n, iv_r, local_r[:, 1])
    orient = 1 if (o_l + o_r) >= 0 else -1

    ys_l = orient * local_l[:, 1]
    ys_r = orient * local_r[:, 1]
    sensors_l = np.column_stack([local_l[:, 0], ys_l])
    sensors_r = np.column_stack([local_r[:, 0], ys_r])

    phys_l = build_foot_physics(
        FL_n, local_l, orient, stance_l, iv_l, fps, foot_len,
        float(body_mass_kg), True,
    )
    phys_r = build_foot_physics(
        FR_n, local_r, orient, stance_r, iv_r, fps, foot_len,
        float(body_mass_kg), False,
    )
    left = _assemble_foot_state(phys_l, stance_l, iv_l, sensors_l, fps, foot_len)
    right = _assemble_foot_state(phys_r, stance_r, iv_r, sensors_r, fps, foot_len)
    session_phys = summarize_session_physics(phys_l, phys_r, float(body_mass_kg))

    step_mm = stride_m * 1000.0 / 2.0
    fwd, n_steps, plant_events = _forward_positions(
        left["intervals"], right["intervals"], n, fps, step_mm
    )

    warnings = []
    if not left["intervals"]:
        warnings.append("no left-foot steps detected")
        fwd["L"] = fwd["R"].copy()
    if not right["intervals"]:
        warnings.append("no right-foot steps detected")
        fwd["R"] = fwd["L"].copy()
    if orient == -1:
        warnings.append("sensor Y axis auto-flipped (COP travelled toe to heel)")

    events, steps = _build_events(left["intervals"], right["intervals"], fps)
    asymmetry = _build_asymmetry(
        left["intervals"], right["intervals"], n, fps, plant_events
    )
    bfx_l, bfy_l = _butterfly_samples(left)
    bfx_r, bfy_r = _butterfly_samples(right)

    left_ex = {
        "gcyc": phys_l["gcyc"],
        "gph": phys_l["gph"],
        "zone": phys_l["zone"],
    }
    right_ex = {
        "gcyc": phys_r["gcyc"],
        "gph": phys_r["gph"],
        "zone": phys_r["zone"],
    }
    anomalies, steps = _detect_step_anomalies(
        steps, left["intervals"], right["intervals"], fps, FL_n, FR_n, asymmetry
    )
    stability = _gait_stability_index(asymmetry, anomalies, len(steps))

    cadence = n_steps / dur * 60.0
    speed_mps = (step_mm * max(n_steps - 1, 0)) / dur / 1000.0

    fmax = float(max(np.percentile(Fg, 98), 1.0))
    grf_all = np.concatenate([left["grf"], right["grf"]])
    grfmax = float(max(np.percentile(grf_all, 98), 1.0))

    def _phys_series(phys):
        zf = phys["zone_force"]
        zp = phys["zone_pressure_kpa"]
        return {
            "grf_n": np.round(phys["grf_n"], 1).tolist(),
            "grf_pct_bw": np.round(phys["grf_pct_bw"], 1).tolist(),
            "grf_rate": np.round(phys["grf_rate"], 0).tolist(),
            "cop_speed": np.round(phys["cop_speed"], 1).tolist(),
            "heel_frac": np.round(np.nan_to_num(phys["heel_frac"], 0), 3).tolist(),
            "fore_frac": np.round(np.nan_to_num(phys["fore_frac"], 0), 3).tolist(),
            "zone_force": [np.round(zf[:, z], 1).tolist() for z in range(4)],
            "zone_pressure_kpa": [np.round(zp[:, z], 1).tolist() for z in range(4)],
            "ankle_moment": np.round(
                np.nan_to_num(phys["ankle_moment"], nan=0.0), 2
            ).tolist(),
        }

    def _foot_payload(pose, forces, fwd_arr, extras, phys):
        stance = pose["stance"]
        cx, cy = pose["copx"], pose["copy"]
        show = stance & np.isfinite(cx) & np.isfinite(cy)
        gcyc = extras["gcyc"]
        return {
            "pitch": np.round(pose["pitch"], 2).tolist(),
            "roll": np.round(pose["roll"], 2).tolist(),
            "lift": np.round(pose["lift"], 1).tolist(),
            "fwd": np.round(fwd_arr, 1).tolist(),
            "pvz": np.round(pose["pvz"], 1).tolist(),
            "st": stance.astype(int).tolist(),
            "cx": [round(float(v), 1) if ok else None for v, ok in zip(cx, show)],
            "cy": [round(float(v), 1) if ok else None for v, ok in zip(cy, show)],
            "f": [np.round(forces[:, j], 1).tolist() for j in range(8)],
            "gcyc": [round(float(v), 1) if np.isfinite(v) else None for v in gcyc],
            "gph": extras["gph"].tolist(),
            "zone": extras["zone"].tolist(),
            "physics": _phys_series(phys),
        }

    return {
        "fps": fps,
        "n": n,
        "dur": round(dur, 2),
        "foot_len_mm": round(foot_len, 1),
        "shoe_us": float(shoe_us),
        "lat": {"L": -lat_off, "R": lat_off},
        "yaw": {"L": TOE_OUT_DEG, "R": -TOE_OUT_DEG},
        "sensors": {
            "L": np.round(left["sensors_mm"], 1).tolist(),
            "R": np.round(right["sensors_mm"], 1).tolist(),
        },
        "zone_names": _ZONE_NAMES,
        "phase_labels": _PHASE_LABELS,
        "fmax": round(fmax, 1),
        "grfmax": round(grfmax, 1),
        "L": _foot_payload(left, FL_n, fwd["L"], left_ex, phys_l),
        "R": _foot_payload(right, FR_n, fwd["R"], right_ex, phys_r),
        "grf": {
            "L": np.round(left["grf"], 1).tolist(),
            "R": np.round(right["grf"], 1).tolist(),
        },
        "physics": {
            "session": session_phys,
            "fsr_scale": round(fsr_scale, 4),
            "strikes": {"L": phys_l["strikes"], "R": phys_r["strikes"]},
        },
        "events": events,
        "steps": steps,
        "anomalies": anomalies,
        "stability": stability,
        "butterfly": {
            "L": {"x": bfx_l, "y": bfy_l},
            "R": {"x": bfx_r, "y": bfy_r},
        },
        "asymmetry": asymmetry,
        "meta": {
            "steps": int(n_steps),
            "cadence_spm": round(cadence, 1),
            "speed_mps": round(speed_mps, 2),
            "stride_m": round(stride_m, 2),
            "duration_s": round(dur, 1),
            "stances_l": len(left["intervals"]),
            "stances_r": len(right["intervals"]),
            "shoe_us": float(shoe_us),
            "foot_len_mm": round(foot_len, 1),
            "flipped": orient == -1,
            "warnings": warnings,
            "stability_index": stability["index"],
            "n_anomalies": len(anomalies),
            "body_mass_kg": float(body_mass_kg),
            "peak_grf_pct_bw_l": session_phys["peak_grf_pct_bw_l"],
            "peak_grf_pct_bw_r": session_phys["peak_grf_pct_bw_r"],
            "strike_pattern_l": session_phys["strike_pattern_l"],
            "strike_pattern_r": session_phys["strike_pattern_r"],
        },
    }


# --------------------------------------------------------------------------
# Clinical 2D snapshot (for PDF / download)
# --------------------------------------------------------------------------

def twin_clinical_snapshot_png(states, dpi=140):
    """
    Render a print-friendly twin summary: sole heatmaps (mean stance load),
    COP butterfly, and measured asymmetry metrics. Returns PNG bytes.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Ellipse, FancyBboxPatch

    L = states["L"]
    R = states["R"]
    sensors = states["sensors"]
    asym = states["asymmetry"]
    meta = states["meta"]
    foot_len = states["foot_len_mm"]
    fmax = max(states["fmax"], 1.0)

    # Mean stance force per sensor
    def mean_stance_f(foot):
        st = np.array(foot["st"], dtype=bool)
        out = []
        for ch in foot["f"]:
            arr = np.array(ch, dtype=float)
            if st.any():
                out.append(float(np.mean(arr[st])))
            else:
                out.append(0.0)
        return np.array(out)

    fl = mean_stance_f(L)
    fr = mean_stance_f(R)

    cmap = LinearSegmentedColormap.from_list(
        "press", ["#0b1220", "#1d4ed8", "#22d3ee", "#fbbf24", "#ef4444"]
    )

    fig = plt.figure(figsize=(10.5, 5.2), facecolor="#0e0e0e")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.15], wspace=0.28)

    def draw_foot(ax, sensors_xy, forces, title, accent):
        ax.set_facecolor("#0f1b2d")
        # sole outline
        outline = Ellipse((0, 0), width=foot_len * 0.42, height=foot_len * 1.05,
                          facecolor="#132848", edgecolor=accent, lw=1.4, alpha=0.9)
        ax.add_patch(outline)
        # IDW heatmap grid
        nx, ny = 48, 96
        xs = np.linspace(-foot_len * 0.22, foot_len * 0.22, nx)
        ys = np.linspace(-foot_len * 0.52, foot_len * 0.52, ny)
        XX, YY = np.meshgrid(xs, ys)
        sx = np.array([p[0] for p in sensors_xy])
        sy = np.array([p[1] for p in sensors_xy])
        Z = np.zeros_like(XX)
        for i in range(8):
            d2 = (XX - sx[i]) ** 2 + (YY - sy[i]) ** 2 + 80.0
            Z += forces[i] / d2
        denom = sum(1.0 / ((XX - sx[i]) ** 2 + (YY - sy[i]) ** 2 + 80.0) for i in range(8))
        Z = Z / denom
        # mask outside ellipse
        mask = (XX / (foot_len * 0.21)) ** 2 + (YY / (foot_len * 0.52)) ** 2 > 1.0
        Z = np.ma.array(Z, mask=mask)
        ax.pcolormesh(xs, ys, Z, cmap=cmap, shading="auto", vmin=0, vmax=fmax * 0.7)
        for i, (x, y) in enumerate(sensors_xy):
            ax.plot(x, y, "o", ms=3.5, color="#e2e8f0", markeredgecolor=accent, markeredgewidth=0.6)
        ax.set_aspect("equal")
        ax.set_xlim(-foot_len * 0.35, foot_len * 0.35)
        ax.set_ylim(-foot_len * 0.6, foot_len * 0.6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#1e3a5f")
        ax.set_title(title, color=accent, fontsize=11, fontweight="bold", pad=8)

    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[0, 1])
    draw_foot(axL, sensors["L"], fl, "Left · mean stance load", "#34d399")
    draw_foot(axR, sensors["R"], fr, "Right · mean stance load", "#fb923c")

    # Butterfly + metrics
    axB = fig.add_subplot(gs[0, 2])
    axB.set_facecolor("#0f1b2d")
    bf = states["butterfly"]
    if bf["L"]["x"]:
        axB.plot(bf["L"]["x"], bf["L"]["y"], color="#34d399", lw=1.0, alpha=0.85, label="L COP")
    if bf["R"]["x"]:
        axB.plot(bf["R"]["x"], bf["R"]["y"], color="#fb923c", lw=1.0, alpha=0.85, label="R COP")
    axB.axhline(0, color="#1e3a5f", lw=0.6)
    axB.axvline(0, color="#1e3a5f", lw=0.6)
    axB.set_aspect("equal")
    axB.set_xlabel("ML (mm)", color="#94a3b8", fontsize=8)
    axB.set_ylabel("AP (mm)", color="#94a3b8", fontsize=8)
    axB.tick_params(colors="#64748b", labelsize=7)
    for spine in axB.spines.values():
        spine.set_color("#1e3a5f")
    axB.set_title("COP butterfly", color="#93c5fd", fontsize=11, fontweight="bold", pad=8)
    axB.legend(loc="upper right", fontsize=7, framealpha=0.3, labelcolor="#cbd5e1")

    def fmt(v, s=""):
        return f"{v:.2f}{s}" if isinstance(v, (int, float)) else "—"

    sp = states.get("physics", {}).get("session", {})
    lines = [
        f"Steps {meta['steps']}   Cadence {meta['cadence_spm']:.0f} spm",
        f"Mass {meta.get('body_mass_kg', '—')} kg  ·  stride {meta['stride_m']:.2f} m (assumed)",
        f"Peak vGRF L/R  {sp.get('peak_grf_pct_bw_l', '—')}% / {sp.get('peak_grf_pct_bw_r', '—')}% BW",
        f"Strike L/R  {meta.get('strike_pattern_l', '—')} / {meta.get('strike_pattern_r', '—')}",
        f"Stance L/R  {fmt(asym['stance_l_s'],'s')} / {fmt(asym['stance_r_s'],'s')}",
        f"Swing  L/R  {fmt(asym['swing_l_s'],'s')} / {fmt(asym['swing_r_s'],'s')}",
        f"Stance asym  {fmt(asym['stance_asym_pct'],'%')}",
        f"Swing asym   {fmt(asym['swing_asym_pct'],'%')}",
        f"Step-time CV {fmt(asym['step_time_cv_pct'],'%')}",
        f"Stride CV L/R {fmt(asym['stride_cv_l_pct'],'%')} / {fmt(asym['stride_cv_r_pct'],'%')}",
    ]
    axB.text(
        0.02, -0.18, "\n".join(lines), transform=axB.transAxes,
        color="#cbd5e1", fontsize=7.5, va="top", family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0e1a2c", edgecolor="#1e3a5f"),
    )

    fig.suptitle(
        "GaitSense Biomechanical Twin · FSR plantar mechanics",
        color="#7eb8f7", fontsize=13, fontweight="bold", y=0.98,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor(),
                bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def twin_snapshot_b64(states):
    return base64.b64encode(twin_clinical_snapshot_png(states)).decode("ascii")


# --------------------------------------------------------------------------
# Three.js viewer
# --------------------------------------------------------------------------

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  html, body { margin:0; padding:0; background:#0e0e0e; overflow:hidden; }
  * { box-sizing:border-box; font-family:-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif; }
  #wrap { position:relative; width:100%; height:__HEIGHT_PX__px; background:#121820;
          border:1px solid #1e3a5f; border-radius:16px; overflow:hidden; }
  #c { width:100%; height:100%; display:block; }
  .hudbox { position:absolute; background:rgba(15,27,45,0.86); border:1px solid #1e3a5f;
            border-radius:12px; padding:10px 14px; color:#cbd5e1; font-size:12px;
            backdrop-filter:blur(6px); pointer-events:none; }
  #hudTL { top:12px; left:12px; min-width:180px; }
  #tTime { font-size:20px; font-weight:800; color:#7eb8f7; font-variant-numeric:tabular-nums; }
  #stepLbl { margin-top:2px; color:#94a3b8; font-size:11px; font-variant-numeric:tabular-nums; }
  .ph { display:flex; align-items:center; gap:6px; margin-top:6px; }
  .ph b { width:56px; font-size:11px; letter-spacing:0.5px; }
  .dot { width:9px; height:9px; border-radius:50%; display:inline-block; }
  .bar { flex:1; height:7px; background:#0e1a2c; border-radius:4px; overflow:hidden; min-width:70px; }
  .bar i { display:block; height:100%; width:0%; border-radius:4px; }
  #hudTR { top:12px; right:12px; text-align:right; letter-spacing:2px; font-size:10px;
           color:#60a5fa; font-weight:700; }
  #metaLine { display:block; margin-top:4px; letter-spacing:0.3px; color:#94a3b8;
              font-weight:500; font-size:11px; }
  #hudAsym { top:110px; right:12px; min-width:168px; pointer-events:none; }
  #hudAsym .ttl { color:#60a5fa; font-weight:700; font-size:10px; letter-spacing:1.5px;
                  margin-bottom:6px; }
  #hudAsym .row { display:flex; justify-content:space-between; gap:10px; margin:3px 0;
                  font-size:11px; font-variant-numeric:tabular-nums; }
  #hudAsym .k { color:#94a3b8; } #hudAsym .v { color:#e2e8f0; font-weight:600; }
  #hudAsym .hi { color:#fbbf24; }
  #hudPhys { top:168px; left:12px; min-width:210px; pointer-events:none; }
  #hudPhys .ttl { color:#34d399; font-weight:700; font-size:10px; letter-spacing:1.5px;
                  margin-bottom:6px; }
  #hudPhys .row { display:flex; justify-content:space-between; gap:10px; margin:3px 0;
                  font-size:11px; font-variant-numeric:tabular-nums; }
  #hudPhys .k { color:#94a3b8; } #hudPhys .v { color:#e2e8f0; font-weight:600; }
  #hudPhys .sub { font-size:10px; color:#64748b; margin-top:4px; line-height:1.35; }
  #hudGait { left:12px; right:12px; bottom:72px; pointer-events:none; padding:8px 12px; }
  #gaitPhaseLbl { font-size:10px; color:#94a3b8; letter-spacing:1px; margin-bottom:4px; }
  #gaitBar { display:flex; height:8px; border-radius:4px; overflow:hidden; background:#0e1a2c; }
  #gaitBar span { flex:1; font-size:0; opacity:0.35; }
  #gaitBar span.on { opacity:1; box-shadow:0 0 8px rgba(96,165,250,0.6); }
  #gaitBar .p0 { background:#64748b; } #gaitBar .p1 { background:#3b82f6; }
  #gaitBar .p2 { background:#22d3ee; } #gaitBar .p3 { background:#34d399; }
  #gaitBar .p4 { background:#fbbf24; } #gaitBar .p5 { background:#475569; }
  #gaitPct { font-size:11px; color:#7eb8f7; font-weight:700; margin-top:4px; }
  #anomBanner { display:none; position:absolute; left:50%; top:58px; transform:translateX(-50%);
                background:rgba(127,29,29,0.88); border:1px solid #ef4444; color:#fecaca;
                padding:6px 14px; border-radius:10px; font-size:11px; font-weight:600;
                pointer-events:none; z-index:5; white-space:nowrap; }
  #ticks .anom { background:#ef4444; height:8px; top:0; width:3px; box-shadow:0 0 6px #ef4444; }
  #ctrl { position:absolute; left:12px; right:12px; bottom:12px; display:flex; flex-wrap:wrap;
          gap:8px; align-items:center; background:rgba(15,27,45,0.9); border:1px solid #1e3a5f;
          border-radius:12px; padding:8px 12px; backdrop-filter:blur(6px); }
  #ctrl button { background:#1d4ed8; color:#fff; border:none; border-radius:8px;
                 padding:6px 12px; font-weight:700; cursor:pointer; font-size:13px; }
  #ctrl button.cam, #ctrl button.stepBtn { background:#0e1a2c; color:#93c5fd;
                 border:1px solid #1e3a5f; padding:5px 10px; font-size:11px; font-weight:600; }
  #ctrl button.cam.on { background:#1d4ed8; color:#fff; border-color:#1d4ed8; }
  #ctrl select { background:#0e1a2c; color:#e2e8f0; border:1px solid #1e3a5f;
                 border-radius:8px; padding:5px 6px; font-size:12px; }
  #scrubWrap { flex:1; position:relative; min-width:120px; height:22px; display:flex;
               align-items:center; }
  #ticks { position:absolute; left:0; right:0; top:2px; height:6px; pointer-events:none; }
  #ticks span { position:absolute; width:2px; height:6px; border-radius:1px; transform:translateX(-1px); }
  #ticks .hsL { background:#34d399; } #ticks .hsR { background:#fb923c; }
  #ticks .to { background:#475569; height:4px; top:1px; }
  #scrub { width:100%; accent-color:#1d4ed8; height:4px; cursor:pointer; position:relative; z-index:1; }
  #tLbl { color:#94a3b8; font-size:11px; min-width:86px; text-align:center;
          font-variant-numeric:tabular-nums; }
  #loopLbl { color:#94a3b8; font-size:11px; display:flex; align-items:center; gap:4px; }
  #loopLbl input { accent-color:#1d4ed8; }
  #err { position:absolute; inset:0; display:none; align-items:center; justify-content:center;
         color:#fca5a5; font-size:14px; text-align:center; padding:30px; }
</style>
<script type="importmap">
{ "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"
} }
</script>
</head>
<body>
<div id="wrap">
  <canvas id="c"></canvas>
  <div class="hudbox" id="hudTL">
    <div id="tTime">0.00 s</div>
    <div id="stepLbl">Step — / —</div>
    <div class="ph"><span class="dot" style="background:#34d399"></span><b id="phL">--</b>
      <div class="bar"><i id="barL" style="background:#34d399"></i></div></div>
    <div class="ph"><span class="dot" style="background:#fb923c"></span><b id="phR">--</b>
      <div class="bar"><i id="barR" style="background:#fb923c"></i></div></div>
  </div>
  <div class="hudbox" id="hudPhys">
    <div class="ttl">PLANTAR MECHANICS</div>
    <div class="row"><span class="k">vGRF L</span><span class="v" id="pGrfL">—</span></div>
    <div class="row"><span class="k">vGRF R</span><span class="v" id="pGrfR">—</span></div>
    <div class="row"><span class="k">Load rate L/R</span><span class="v" id="pRate">—</span></div>
    <div class="row"><span class="k">CoP speed L/R</span><span class="v" id="pCopV">—</span></div>
    <div class="row"><span class="k">Zone load L</span><span class="v" id="pZoneL">—</span></div>
    <div class="row"><span class="k">Zone load R</span><span class="v" id="pZoneR">—</span></div>
    <div class="sub" id="pStrike">—</div>
  </div>
  <div class="hudbox" id="hudTR">BIOMECHANICAL TWIN<span id="metaLine"></span></div>
  <div class="hudbox" id="hudAsym">
    <div class="ttl">ASYMMETRY · MEASURED</div>
    <div class="row"><span class="k">Stance L/R</span><span class="v" id="aSt">—</span></div>
    <div class="row"><span class="k">Swing L/R</span><span class="v" id="aSw">—</span></div>
    <div class="row"><span class="k">Stance asym</span><span class="v" id="aStA">—</span></div>
    <div class="row"><span class="k">Swing asym</span><span class="v" id="aSwA">—</span></div>
    <div class="row"><span class="k">Step-time CV</span><span class="v hi" id="aCV">—</span></div>
  </div>
  <div id="anomBanner"></div>
  <div class="hudbox" id="hudGait">
    <div id="gaitPhaseLbl">GAIT CYCLE · 0%</div>
    <div id="gaitBar">
      <span class="p0" title="IC">IC</span><span class="p1" title="LR">LR</span>
      <span class="p2" title="MS">MS</span><span class="p3" title="TS">TS</span>
      <span class="p4" title="PSw">PSw</span><span class="p5" title="Sw">Sw</span>
    </div>
    <div id="gaitPct">Initial contact</div>
  </div>
  <div id="ctrl">
    <button id="bPlay">&#10074;&#10074;</button>
    <button class="stepBtn" id="bPrev" title="Previous heel strike">&#9664; Step</button>
    <button class="stepBtn" id="bNext" title="Next heel strike">Step &#9654;</button>
    <button class="stepBtn" id="bAnom" title="Next abnormal step">⚠ Anom</button>
    <select id="selSpeed">
      <option value="0.25">0.25x</option><option value="0.5">0.5x</option>
      <option value="1" selected>1x</option><option value="2">2x</option>
      <option value="4">4x</option>
    </select>
    <select id="selMode" title="Timeline mode">
      <option value="time" selected>Time</option>
      <option value="cycle">Gait %</option>
    </select>
    <div id="scrubWrap"><div id="ticks"></div><input id="scrub" type="range" min="0" max="100" step="0.01" value="0"/></div>
    <span id="tLbl">0.0 / 0.0 s</span>
    <span style="display:flex;gap:4px;">
      <button class="cam on" data-cam="follow">Follow</button>
      <button class="cam" data-cam="side">Side</button>
      <button class="cam" data-cam="top">Top</button>
      <button class="cam" data-cam="free">Free</button>
    </span>
    <label id="loopLbl"><input type="checkbox" id="chkLoop" checked/>loop</label>
  </div>
  <div id="err">Loading biomechanical twin viewer…<br/><span style="font-size:12px;color:#94a3b8">
    Requires three.js from cdn.jsdelivr.net (first load only).</span></div>
</div>
<script id="twin-data" type="application/json">__DATA_JSON__</script>
<script>
  setTimeout(function(){
    if(!window.__twinBooted){
      var err = document.getElementById('err');
      err.style.display='flex';
      if (window.__twinError) {
        err.innerHTML = 'Twin viewer failed to start:<br/><span style="font-size:12px;color:#fecaca">' +
          window.__twinError + '</span>';
      }
    }
  }, 8000);
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

let DATA;
try {
  DATA = JSON.parse(document.getElementById('twin-data').textContent);
const FPS = DATA.fps, N = DATA.n, DUR = DATA.dur;
const D2R = Math.PI / 180;
const ACCENT = { L: 0x34d399, R: 0xfb923c };
const FOOT_LEN = DATA.foot_len_mm || 260;

const wrap = document.getElementById('wrap');
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.45;
renderer.sortObjects = true;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x121820);
scene.fog = new THREE.Fog(0x121820, 2200, 5500);

const camera = new THREE.PerspectiveCamera(42, 2, 5, 12000);
camera.position.set(420, 330, 620);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 90, 0);
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 150;
controls.maxDistance = 3500;

// Brighter multi-light rig so the shoe reads clearly without washing out the heatmap
scene.add(new THREE.AmbientLight(0xb8c9e8, 0.55));
scene.add(new THREE.HemisphereLight(0xd8e6ff, 0x2a3548, 1.15));
const rig = new THREE.Group();
scene.add(rig);
const sun = new THREE.DirectionalLight(0xfff6ea, 2.35);
sun.position.set(280, 920, 340);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
sun.shadow.camera.left = -700; sun.shadow.camera.right = 700;
sun.shadow.camera.top = 700; sun.shadow.camera.bottom = -700;
sun.shadow.camera.near = 100; sun.shadow.camera.far = 2400;
sun.shadow.bias = -0.00035;
rig.add(sun); rig.add(sun.target);
const fill = new THREE.DirectionalLight(0x9ec5ff, 1.15);
fill.position.set(-420, 380, -180);
rig.add(fill);
const rim = new THREE.DirectionalLight(0xffd6b8, 0.65);
rim.position.set(120, 180, -420);
rig.add(rim);
const bounce = new THREE.DirectionalLight(0xa8c4ff, 0.45);
bounce.position.set(-200, 80, 280);
rig.add(bounce);
const accentLight = new THREE.PointLight(0x60a5fa, 1.1, 2800);
accentLight.position.set(-280, 300, -160);
rig.add(accentLight);

const gplane = new THREE.Mesh(
  new THREE.PlaneGeometry(9000, 9000).rotateX(-Math.PI / 2),
  new THREE.MeshStandardMaterial({ color: 0x152033, roughness: 0.92, metalness: 0.05 })
);
gplane.receiveShadow = true;
scene.add(gplane);
const grid = new THREE.GridHelper(9000, 90, 0x3b6ea5, 0x1c2e44);
grid.position.y = 0.4;
grid.material.transparent = true;
grid.material.opacity = 0.42;
scene.add(grid);

function smoothstepf(a, b, x) {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
}

// Sole footprint for FSR heatmap — decoupled from visual shell.
const HM_HALF_W = () => FOOT_LEN * 0.21;
const HM_HALF_H = () => FOOT_LEN * 0.51;
const HM_PLANE_Y = 2.8;

function footShellMaterial(accentHex) {
  return new THREE.MeshPhysicalMaterial({
    color: 0x7eb8f7,
    transparent: true,
    opacity: 0.24,
    roughness: 0.38,
    metalness: 0.06,
    clearcoat: 0.55,
    clearcoatRoughness: 0.35,
    transmission: 0.12,
    thickness: 6,
    ior: 1.38,
    side: THREE.DoubleSide,
    depthWrite: false,
    emissive: accentHex,
    emissiveIntensity: 0.12,
  });
}

/**
 * Smooth insole-shaped shell (single mesh — no floating spheres / fins).
 * Built in mm: Y up, heel at +Z, toes at −Z (matches FSR sensor frame).
 */
function buildFootShellGeometry(mirror, footLen) {
  const s = footLen / 260;
  const mx = mirror ? -1 : 1;
  const raw = [
    [0, -122], [20, -116], [36, -98], [44, -72], [46, -38], [47, 0],
    [48, 38], [46, 74], [40, 104], [26, 124], [8, 134], [0, 136],
    [-8, 134], [-26, 124], [-40, 104], [-46, 74], [-48, 38], [-47, 0],
    [-46, -38], [-44, -72], [-36, -98], [-20, -116],
  ];
  const pts = raw.map(p => new THREE.Vector2(p[0] * s * mx, p[1] * s));
  const shape = new THREE.Shape();
  shape.moveTo(pts[0].x, pts[0].y);
  for (let i = 1; i < pts.length; i++) shape.lineTo(pts[i].x, pts[i].y);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 34 * s,
    bevelEnabled: true,
    bevelThickness: 9 * s,
    bevelSize: 7 * s,
    bevelSegments: 4,
    curveSegments: 14,
    steps: 1,
  });
  geo.translate(0, 0, 6 * s);

  const pos = geo.attributes.position;
  const halfAp = 136 * s;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const ap = y / halfAp;
    const hz = Math.min(Math.max(z / (52 * s), 0), 1);
    x *= 1 - 0.32 * hz * hz;
    const toeTaper = smoothstepf(0.45, 0.98, Math.abs(ap));
    y = y * (1 - 0.18 * hz * hz * toeTaper);
    z *= 1 - 0.42 * smoothstepf(0.25, 0.95, Math.abs(ap)) * hz;
    if (hz > 0.55 && mx * x > 8 * s) {
      const arch = Math.exp(-Math.pow((ap + 0.05) / 0.38, 2));
      z += 5.5 * s * arch * Math.min(mx * x / (38 * s), 1);
    }
    if (hz < 0.2 && ap < -0.42) {
      z -= 2.5 * s * smoothstepf(-1, -0.42, ap);
    }
    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  geo.rotateX(-Math.PI / 2);
  return geo;
}

function buildAnkleCuff(mirror, footLen, mat) {
  const mx = mirror ? -1 : 1;
  const s = footLen / 260;
  const cuff = new THREE.Mesh(
    new THREE.TorusGeometry(22 * s, 4 * s, 10, 28).rotateX(Math.PI / 2),
    mat
  );
  cuff.position.set(4 * mx * s, 30 * s, footLen * 0.34);
  return cuff;
}

function buildSensorPads(side, accent) {
  const sensors = DATA.sensors[side];
  const group = new THREE.Group();
  const markers = [];
  const ringGeo = new THREE.CylinderGeometry(10, 10, 2.5, 18);
  for (let i = 0; i < 8; i++) {
    const mat = new THREE.MeshBasicMaterial({
      color: accent,
      transparent: true,
      opacity: 0.55,
      depthWrite: false,
    });
    const pad = new THREE.Mesh(ringGeo, mat);
    pad.rotation.x = Math.PI / 2;
    pad.position.set(sensors[i][0], HM_PLANE_Y + 1.8, -sensors[i][1]);
    pad.renderOrder = 12;
    const core = new THREE.Mesh(
      new THREE.SphereGeometry(4.5, 12, 10),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9 })
    );
    core.position.y = 1.2;
    pad.add(core);
    group.add(pad);
    markers.push({ pad, mat, core });
  }
  return { group, markers };
}

function updateSensorPads(markers, forces, fmax) {
  for (let i = 0; i < 8; i++) {
    const f = forces[i] || 0;
    const t = Math.min(f / fmax, 1);
    const col = heatColor(t);
    markers[i].mat.color.copy(col);
    markers[i].mat.opacity = 0.35 + t * 0.6;
    markers[i].pad.scale.set(0.85 + t * 0.5, 1, 0.85 + t * 0.5);
    markers[i].core.material.opacity = 0.4 + t * 0.55;
    markers[i].core.scale.setScalar(0.7 + t * 0.9);
  }
}

function buildFootVisual(side, footLen) {
  const isL = side === 'L';
  const accent = ACCENT[side];
  const group = new THREE.Group();
  const shellMat = footShellMaterial(accent);
  const geo = buildFootShellGeometry(isL, footLen);
  const shell = new THREE.Mesh(geo, shellMat);
  shell.renderOrder = 3;
  group.add(shell);
  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(geo, 18),
    new THREE.LineBasicMaterial({
      color: accent, transparent: true, opacity: 0.22, depthWrite: false,
    })
  );
  edges.renderOrder = 4;
  group.add(edges);
  group.add(buildAnkleCuff(isL, footLen, shellMat));
  group.position.y = 8;
  return group;
}

function heatColor(t) {
  // blue -> cyan -> yellow -> red
  t = Math.min(Math.max(t, 0), 1);
  const c = new THREE.Color();
  if (t < 0.33) c.setHSL(0.62 - 0.12 * (t / 0.33), 0.9, 0.22 + 0.25 * (t / 0.33));
  else if (t < 0.66) c.setHSL(0.50 - 0.35 * ((t - 0.33) / 0.33), 0.95, 0.47);
  else c.setHSL(0.12 - 0.12 * ((t - 0.66) / 0.34), 0.95, 0.50);
  return c;
}

function makeHeatmap(side) {
  const W = 64, H = 128;
  const cnv = document.createElement('canvas');
  cnv.width = W; cnv.height = H;
  const ctx = cnv.getContext('2d');
  const img = ctx.createImageData(W, H);
  const tex = new THREE.CanvasTexture(cnv);
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  const sx = FOOT_LEN * 0.42, sy = FOOT_LEN * 1.02;
  const plane = new THREE.Mesh(
    new THREE.PlaneGeometry(sx, sy).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({
      map: tex, transparent: true, opacity: 0.95, depthWrite: false,
      side: THREE.DoubleSide,
    })
  );
  plane.position.y = HM_PLANE_Y;
  plane.renderOrder = 6;
  return { plane, cnv, ctx, img, W, H, tex, sensors: DATA.sensors[side] };
}

function updateHeatmap(hm, forces, fmax) {
  const { img, W, H, sensors, ctx, tex } = hm;
  const data = img.data;
  const halfW = HM_HALF_W(), halfH = HM_HALF_H();
  for (let j = 0; j < H; j++) {
    const y = ((j + 0.5) / H - 0.5) * 2 * halfH; // AP
    for (let i = 0; i < W; i++) {
      const x = ((i + 0.5) / W - 0.5) * 2 * halfW;
      // elliptical sole mask
      if ((x / halfW) ** 2 + (y / halfH) ** 2 > 1.0) {
        const o = (j * W + i) * 4;
        data[o] = data[o+1] = data[o+2] = 0; data[o+3] = 0;
        continue;
      }
      let num = 0, den = 0;
      for (let s = 0; s < 8; s++) {
        const dx = x - sensors[s][0], dy = y - sensors[s][1];
        const w = 1 / (dx * dx + dy * dy + 90);
        num += forces[s] * w;
        den += w;
      }
      const t = Math.min((num / den) / fmax, 1);
      const col = heatColor(t);
      const o = (j * W + i) * 4;
      data[o] = (col.r * 255) | 0;
      data[o+1] = (col.g * 255) | 0;
      data[o+2] = (col.b * 255) | 0;
      data[o+3] = Math.min(40 + t * 215, 255) | 0;
    }
  }
  ctx.putImageData(img, 0, 0);
  tex.needsUpdate = true;
}

const feet = {};
const trails = {};
const tmpV = new THREE.Vector3();

function buildFoot(side) {
  const isL = side === 'L';
  const color = ACCENT[side];
  const root = new THREE.Group();
  const yawG = new THREE.Group();
  const rollG = new THREE.Group();
  const pivotG = new THREE.Group();
  const meshG = new THREE.Group();
  const soleAnchor = new THREE.Group();
  root.add(yawG); yawG.add(rollG); rollG.add(pivotG); pivotG.add(meshG);
  yawG.rotation.y = DATA.yaw[side] * D2R;

  const footVisual = buildFootVisual(isL, FOOT_LEN);
  meshG.add(footVisual);

  const hm = makeHeatmap(side);
  soleAnchor.add(hm.plane);

  const sensorPads = buildSensorPads(side, color);
  soleAnchor.add(sensorPads.group);

  meshG.add(soleAnchor);

  const cop = new THREE.Mesh(
    new THREE.SphereGeometry(6, 16, 12),
    new THREE.MeshBasicMaterial({ color: color })
  );
  cop.position.y = HM_PLANE_Y + 2;
  cop.renderOrder = 10;
  soleAnchor.add(cop);

  const arrow = new THREE.ArrowHelper(
    new THREE.Vector3(0, 1, 0), new THREE.Vector3(), 100, color, 24, 11
  );
  scene.add(arrow);

  scene.add(root);
  feet[side] = {
    root, rollG, pivotG, meshG, soleAnchor, hm, cop, arrow,
    sensorMarkers: sensorPads.markers, d: DATA[side],
  };

  const MAXP = 600;
  const tgeo = new THREE.BufferGeometry();
  tgeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MAXP * 3), 3));
  tgeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(MAXP * 3), 3));
  tgeo.setDrawRange(0, 0);
  const tline = new THREE.Line(tgeo,
    new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.9 }));
  tline.frustumCulled = false;
  scene.add(tline);
  trails[side] = { line: tline, pts: [], max: MAXP, base: new THREE.Color(color) };
}
buildFoot('L');
buildFoot('R');

// -------- COP butterfly on ground (clinical plot, world-fixed near origin) --------
(function buildButterfly() {
  const g = new THREE.Group();
  g.position.set(220, 1.5, 0);
  const plate = new THREE.Mesh(
    new THREE.PlaneGeometry(220, 280).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({ color: 0x0f1b2d, transparent: true, opacity: 0.75 })
  );
  g.add(plate);
  const axes = new THREE.Group();
  const mkLine = (a, b, col) => {
    const geo = new THREE.BufferGeometry().setFromPoints([a, b]);
    return new THREE.Line(geo, new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.45 }));
  };
  axes.add(mkLine(new THREE.Vector3(-90, 0.2, 0), new THREE.Vector3(90, 0.2, 0), 0x1e3a5f));
  axes.add(mkLine(new THREE.Vector3(0, 0.2, -120), new THREE.Vector3(0, 0.2, 120), 0x1e3a5f));
  g.add(axes);

  function bfLine(side, col) {
    const bf = DATA.butterfly[side];
    if (!bf.x.length) return null;
    const pts = bf.x.map((x, i) => new THREE.Vector3(x * 0.7, 0.5, -bf.y[i] * 0.7));
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const line = new THREE.Line(geo, new THREE.LineBasicMaterial({
      color: col, transparent: true, opacity: 0.9
    }));
    g.add(line);
    return line;
  }
  bfLine('L', ACCENT.L);
  bfLine('R', ACCENT.R);
  scene.add(g);
})();

function pushTrail(side, wpos, t) {
  const tr = trails[side];
  tr.pts.push({ x: wpos.x, y: 1.2, z: wpos.z, t });
  if (tr.pts.length > tr.max) tr.pts.shift();
}
function clearTrails() { trails.L.pts.length = 0; trails.R.pts.length = 0; }
function drawTrails(now) {
  for (const side of ['L', 'R']) {
    const tr = trails[side];
    const posA = tr.line.geometry.attributes.position;
    const colA = tr.line.geometry.attributes.color;
    let m = 0;
    for (const p of tr.pts) {
      const age = Math.min((now - p.t) / 3.0, 1);
      if (age >= 1) continue;
      posA.setXYZ(m, p.x, p.y, p.z);
      const k = 1 - age;
      colA.setXYZ(m, tr.base.r * k, tr.base.g * k, tr.base.b * k);
      m++;
    }
    posA.needsUpdate = true;
    colA.needsUpdate = true;
    tr.line.geometry.setDrawRange(0, m);
  }
}

// -------- UI wiring --------
let simT = 0, playing = true, speed = 1, loop = true;
let camMode = 'follow';
let followZ = 0;
let lastWall = performance.now();
let hmFrame = 0;

const el = id => document.getElementById(id);
const bPlay = el('bPlay'), scrub = el('scrub'), tLbl = el('tLbl');
scrub.max = DUR;

const STEPS = DATA.steps || [];
const EVENTS = DATA.events || [];
const ASYM = DATA.asymmetry || {};
const ANOMS = DATA.anomalies || [];
const PHASES = DATA.phase_labels || ['IC','LR','MS','TS','PSw','Sw'];
const ZONES = DATA.zone_names || ['HEEL','MID','FORE','TOE'];
const SESS_PHYS = (DATA.physics && DATA.physics.session) || {};
const ZONE_LABELS = ['Heel','Mid','Fore','Toe'];

function fmt(v, d=2) { return (v == null || Number.isNaN(v)) ? '—' : Number(v).toFixed(d); }

function lerpPhys(footSide, key, i0, i1, a) {
  const arr = (DATA[footSide].physics && DATA[footSide].physics[key]) || [];
  return lerpArr(arr, i0, i1, a);
}

function zoneDominant(footSide, i0, i1, a) {
  const zf = DATA[footSide].physics && DATA[footSide].physics.zone_force;
  if (!zf || !zf.length) return '—';
  const sums = [0, 0, 0, 0];
  for (let z = 0; z < 4; z++) {
    sums[z] = lerpArr(zf[z], i0, i1, a);
  }
  const mx = Math.max(...sums);
  if (mx < 1) return '—';
  return ZONE_LABELS[sums.indexOf(mx)];
}

el('metaLine').innerHTML =
  DATA.meta.steps + ' steps &middot; ' + DATA.meta.cadence_spm + ' spm &middot; ~' +
  DATA.meta.speed_mps + ' m/s<br/>' +
  (DATA.meta.body_mass_kg || '—') + ' kg &middot; strike L ' +
  (DATA.meta.strike_pattern_l || SESS_PHYS.strike_pattern_l || '—') + ' / R ' +
  (DATA.meta.strike_pattern_r || SESS_PHYS.strike_pattern_r || '—');
el('pStrike').textContent =
  'Peak vGRF ' + fmt(SESS_PHYS.peak_grf_pct_bw_l, 0) + '% / ' +
  fmt(SESS_PHYS.peak_grf_pct_bw_r, 0) + '% BW · mean load rate ' +
  fmt(SESS_PHYS.mean_loading_rate_l, 0) + ' / ' +
  fmt(SESS_PHYS.mean_loading_rate_r, 0) + ' N/s';
el('aSt').textContent = fmt(ASYM.stance_l_s, 2) + ' / ' + fmt(ASYM.stance_r_s, 2) + ' s';
el('aSw').textContent = fmt(ASYM.swing_l_s, 2) + ' / ' + fmt(ASYM.swing_r_s, 2) + ' s';
el('aStA').textContent = fmt(ASYM.stance_asym_pct, 1) + '%';
el('aSwA').textContent = fmt(ASYM.swing_asym_pct, 1) + '%';
el('aCV').textContent = fmt(ASYM.step_time_cv_pct, 2) + '%';

// scrub event ticks + anomaly markers
(function paintTicks() {
  const box = el('ticks');
  box.innerHTML = '';
  for (const ev of EVENTS) {
    if (ev.kind !== 'HS' && ev.kind !== 'TO') continue;
    const sp = document.createElement('span');
    sp.style.left = ((ev.t / DUR) * 100) + '%';
    if (ev.kind === 'HS') sp.className = ev.foot === 'L' ? 'hsL' : 'hsR';
    else sp.className = 'to';
    box.appendChild(sp);
  }
  for (const a of ANOMS) {
    const sp = document.createElement('span');
    sp.className = 'anom';
    sp.style.left = ((a.t / DUR) * 100) + '%';
    sp.title = 'Step ' + a.step + ': ' + (a.reasons || []).join(', ');
    box.appendChild(sp);
  }
})();

function currentStep(T) {
  let cur = 0;
  for (const s of STEPS) {
    if (s.t <= T + 1e-6) cur = s.step;
    else break;
  }
  return cur;
}

function jumpStep(dir) {
  const cur = currentStep(simT);
  let target = null;
  if (dir > 0) {
    for (const s of STEPS) { if (s.step > cur) { target = s.t; break; } }
    if (target == null && STEPS.length) target = STEPS[STEPS.length - 1].t;
  } else {
    for (let i = STEPS.length - 1; i >= 0; i--) {
      if (STEPS[i].step < cur || (STEPS[i].step === cur && STEPS[i].t < simT - 0.05)) {
        target = STEPS[i].t; break;
      }
    }
    if (target == null) target = 0;
  }
  clearTrails();
  simT = Math.min(Math.max(target, 0), DUR);
  apply(simT);
}

el('bPrev').addEventListener('click', () => jumpStep(-1));
el('bNext').addEventListener('click', () => jumpStep(1));
el('bAnom').addEventListener('click', () => {
  if (!ANOMS.length) return;
  const cur = currentStep(simT);
  let target = ANOMS.find(a => a.step > cur);
  if (!target) target = ANOMS[0];
  clearTrails();
  simT = Math.min(Math.max(target.t, 0), DUR);
  apply(simT);
});

let timelineMode = 'time';

function lerpArr(arr, i0, i1, a) {
  if (arr[i0] == null && arr[i1] == null) return 0;
  if (arr[i0] == null) return arr[i1];
  if (arr[i1] == null) return arr[i0];
  return arr[i0] + (arr[i1] - arr[i0]) * a;
}

function apply(T) {
  const fi = Math.min(Math.max(T * FPS, 0), N - 1);
  const i0 = Math.floor(fi);
  const i1 = Math.min(i0 + 1, N - 1);
  const a = fi - i0;
  hmFrame++;

  let bodyZ = 0;
  let leadPhase = 5, leadGcyc = 0, leadZone = 0;
  for (const side of ['L', 'R']) {
    const F = feet[side], d = F.d;
    const fwd = lerpArr(d.fwd, i0, i1, a);
    F.root.position.set(DATA.lat[side], lerpArr(d.lift, i0, i1, a), -fwd);
    F.rollG.rotation.z = lerpArr(d.roll, i0, i1, a) * D2R;
    const pz = lerpArr(d.pvz, i0, i1, a);
    F.pivotG.position.z = pz;
    F.meshG.position.z = -pz;
    F.pivotG.rotation.x = lerpArr(d.pitch, i0, i1, a) * D2R;
    bodyZ += -fwd * 0.5;

    const stance = d.st[i0] > 0;

    const gph = Math.round(lerpArr(d.gph, i0, i1, a));
    const gzone = Math.round(lerpArr(d.zone, i0, i1, a));
    const gcyc = lerpArr(d.gcyc, i0, i1, a);
    if (side === 'L' || (feet.L.d.st[i0] === 0 && stance)) {
      leadPhase = gph; leadGcyc = gcyc; leadZone = gzone;
    }

    if ((hmFrame & 1) === 0) {
      const forces = [];
      for (let s = 0; s < 8; s++) forces.push(lerpArr(d.f[s], i0, i1, a));
      updateHeatmap(F.hm, forces, DATA.fmax);
      updateSensorPads(F.sensorMarkers, forces, DATA.fmax);
      F.hm.plane.visible = stance || forces.some(v => v > 1);
    }

    const cxOK = d.cx[i0] != null && d.cx[i1] != null;
    if (stance && cxOK) {
      F.cop.visible = true;
      const cpx = lerpArr(d.cx, i0, i1, a), cpy = lerpArr(d.cy, i0, i1, a);
      F.cop.position.set(cpx, 4, -cpy);
      F.cop.getWorldPosition(tmpV);
      const gPct = lerpPhys(side, 'grf_pct_bw', i0, i1, a);
      const g = Math.min(gPct / 120.0, 1);
      F.arrow.visible = true;
      F.arrow.position.set(tmpV.x, 2, tmpV.z);
      F.arrow.setLength(12 + 170 * g, 22, 10);
      if (playing) pushTrail(side, tmpV, simT);
    } else {
      F.cop.visible = false;
      F.arrow.visible = false;
    }

    const phEl = el('ph' + side), barEl = el('bar' + side);
    const zname = ZONES[gzone] || '';
    phEl.textContent = stance ? ('STANCE·' + zname) : 'SWING';
    phEl.style.color = stance ? '#e2e8f0' : '#64748b';
    barEl.style.width =
      (Math.min(lerpPhys(side, 'grf_pct_bw', i0, i1, a) / 120.0, 1) * 100) + '%';
  }

  // Plantar mechanics HUD
  const grfLn = lerpPhys('L', 'grf_n', i0, i1, a);
  const grfRn = lerpPhys('R', 'grf_n', i0, i1, a);
  const grfLp = lerpPhys('L', 'grf_pct_bw', i0, i1, a);
  const grfRp = lerpPhys('R', 'grf_pct_bw', i0, i1, a);
  el('pGrfL').textContent = fmt(grfLn, 0) + ' N · ' + fmt(grfLp, 0) + '% BW';
  el('pGrfR').textContent = fmt(grfRn, 0) + ' N · ' + fmt(grfRp, 0) + '% BW';
  el('pRate').textContent =
    fmt(lerpPhys('L', 'grf_rate', i0, i1, a), 0) + ' / ' +
    fmt(lerpPhys('R', 'grf_rate', i0, i1, a), 0) + ' N/s';
  el('pCopV').textContent =
    fmt(lerpPhys('L', 'cop_speed', i0, i1, a), 0) + ' / ' +
    fmt(lerpPhys('R', 'cop_speed', i0, i1, a), 0) + ' mm/s';
  el('pZoneL').textContent = zoneDominant('L', i0, i1, a);
  el('pZoneR').textContent = zoneDominant('R', i0, i1, a);

  // Gait-cycle phase bar
  document.querySelectorAll('#gaitBar span').forEach((sp, idx) => {
    sp.classList.toggle('on', idx === leadPhase);
  });
  const phaseName = PHASES[leadPhase] || '—';
  const phaseLong = {IC:'Initial contact',LR:'Loading response',MS:'Midstance',
    TS:'Terminal stance',PSw:'Pre-swing',Sw:'Swing'}[phaseName] || phaseName;
  el('gaitPhaseLbl').textContent = 'GAIT CYCLE · ' + (isFinite(leadGcyc) ? leadGcyc.toFixed(0) : '—') + '%';
  el('gaitPct').textContent = phaseLong + ' · ' + (ZONES[leadZone] || '—') + ' zone';

  // Anomaly banner for current step
  const stepN = currentStep(T);
  const anom = ANOMS.find(x => x.step === stepN);
  const banner = el('anomBanner');
  if (anom) {
    banner.style.display = 'block';
    banner.textContent = '⚠ Step ' + anom.step + ' abnormal · ' +
      (anom.reasons || []).join(' · ');
  } else {
    banner.style.display = 'none';
  }

  rig.position.z = bodyZ;
  gplane.position.z = bodyZ;
  grid.position.z = Math.round(bodyZ / 100) * 100;
  if (camMode === 'follow') {
    const dz = bodyZ - followZ;
    controls.target.z += dz;
    camera.position.z += dz;
  }
  followZ = bodyZ;

  el('tTime').textContent = T.toFixed(2) + ' s';
  el('stepLbl').textContent = 'Step ' + (stepN || '—') + ' / ' + (STEPS.length || '—');
  if (timelineMode === 'cycle' && isFinite(leadGcyc)) {
    tLbl.textContent = leadGcyc.toFixed(0) + '% cycle';
  } else {
    tLbl.textContent = T.toFixed(1) + ' / ' + DUR.toFixed(1) + ' s';
  }
  if (document.activeElement !== scrub) scrub.value = T;
}

function setCam(mode) {
  document.querySelectorAll('#ctrl .cam').forEach(b =>
    b.classList.toggle('on', b.dataset.cam === mode));
  if (mode !== 'free') camMode = 'follow'; else camMode = 'free';
  const bz = followZ;
  if (mode === 'follow') {
    camera.position.set(420, 330, bz + 620);
    controls.target.set(0, 90, bz);
  } else if (mode === 'side') {
    camera.position.set(680, 210, bz - 30);
    controls.target.set(0, 100, bz);
  } else if (mode === 'top') {
    camera.position.set(0, 980, bz + 1);
    controls.target.set(0, 0, bz);
  }
}
document.querySelectorAll('#ctrl .cam').forEach(b =>
  b.addEventListener('click', () => setCam(b.dataset.cam)));

bPlay.addEventListener('click', () => {
  playing = !playing;
  bPlay.innerHTML = playing ? '&#10074;&#10074;' : '&#9654;';
});
el('selSpeed').addEventListener('change', e => { speed = parseFloat(e.target.value); });
el('selMode').addEventListener('change', e => { timelineMode = e.target.value; apply(simT); });
el('chkLoop').addEventListener('change', e => { loop = e.target.checked; });
scrub.addEventListener('input', e => {
  const v = parseFloat(e.target.value);
  if (Math.abs(v - simT) > 0.4) clearTrails();
  simT = v;
  apply(simT);
});

function fit() {
  const w = wrap.clientWidth, h = wrap.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(fit).observe(wrap);
fit();

function tick(now) {
  const dt = (now - lastWall) / 1000;
  lastWall = now;
  if (playing) {
    simT += dt * speed;
    if (simT > DUR) {
      if (loop) { simT = 0; clearTrails(); }
      else { simT = DUR; playing = false; bPlay.innerHTML = '&#9654;'; }
    }
  }
  apply(simT);
  drawTrails(simT);
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(tick);
}
apply(0);
window.__twinBooted = true;
document.getElementById('err').style.display = 'none';
requestAnimationFrame(tick);

} catch (bootErr) {
  window.__twinError = bootErr.message || String(bootErr);
  const errEl = document.getElementById('err');
  errEl.style.display = 'flex';
  errEl.innerHTML = 'Twin viewer failed to start:<br/><span style="font-size:12px;color:#fecaca">' +
    window.__twinError + '</span><br/><span style="font-size:11px;color:#94a3b8">' +
    'If this mentions import or fetch, check that cdn.jsdelivr.net is reachable.</span>';
  console.error(bootErr);
}
</script>
</body>
</html>
"""


def _json_safe(obj):
    """Recursively replace NaN/Inf so JSON.parse works in the browser."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            return None
        return v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def build_twin_html(states, height_px=640):
    safe = _json_safe(states)
    data_json = json.dumps(safe, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return (
        _HTML_TEMPLATE
        .replace("__HEIGHT_PX__", str(int(height_px)))
        .replace("__DATA_JSON__", data_json)
    )


# --------------------------------------------------------------------------
# Streamlit section
# --------------------------------------------------------------------------

def render_digital_twin_section(
    df,
    key_prefix="twin",
    height=720,
    stride_m=DEFAULT_STRIDE_M,
    shoe_us=None,
    body_mass_kg=DEFAULT_BODY_MASS_KG,
    show_header=True,
):
    """
    Render Digital Twin Replay with shoe-size control, 3D viewer, clinical
    snapshot download, and measured asymmetry metrics. Returns states dict
    (including snapshot_b64 + asymmetry) or None.
    """
    import streamlit as st
    import streamlit.components.v1 as components

    if show_header:
        st.markdown(
            '<p class="section-header">Digital Twin Replay</p>',
            unsafe_allow_html=True,
        )

    c_shoe, c_mass, c_stride, _ = st.columns([1, 1, 1, 1])
    with c_shoe:
        shoe_val = st.select_slider(
            "Shoe size (US men)",
            options=[5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 13],
            value=float(shoe_us) if shoe_us is not None else DEFAULT_SHOE_US,
            key=f"{key_prefix}_shoe",
            help="Scales foot geometry and sensor layout to foot length.",
        )
    with c_mass:
        mass_val = st.number_input(
            "Body mass (kg)",
            min_value=35.0,
            max_value=150.0,
            value=float(body_mass_kg),
            step=1.0,
            key=f"{key_prefix}_mass",
            help="Calibrates FSR units to Newtons via body-weight constraint.",
        )
    with c_stride:
        stride_val = st.number_input(
            "Assumed stride (m)",
            min_value=0.4,
            max_value=2.0,
            value=float(stride_m),
            step=0.05,
            key=f"{key_prefix}_stride",
            help="FSRs cannot measure step length; override if 2MWT distance is known.",
        )

    try:
        states = reconstruct_walk(
            df, stride_m=stride_val, shoe_us=shoe_val, body_mass_kg=mass_val,
        )
    except TwinError as e:
        st.info(f"Digital twin unavailable for this recording: {e}")
        return None
    except Exception as e:
        st.warning(f"Digital twin reconstruction failed: {e}")
        return None

    # Clinical snapshot (for PDF / download)
    try:
        snap_png = twin_clinical_snapshot_png(states)
        states["snapshot_b64"] = base64.b64encode(snap_png).decode("ascii")
    except Exception as e:
        snap_png = None
        states["snapshot_b64"] = None
        st.caption(f"Twin snapshot unavailable: {e}")

    m = states["meta"]
    a = states["asymmetry"]
    stab = states.get("stability", {})
    sp = states.get("physics", {}).get("session", {})
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Steps", m["steps"])
    c2.metric("Peak vGRF L", f"{sp.get('peak_grf_pct_bw_l', m.get('peak_grf_pct_bw_l', '—'))}% BW")
    c3.metric("Peak vGRF R", f"{sp.get('peak_grf_pct_bw_r', m.get('peak_grf_pct_bw_r', '—'))}% BW")
    c4.metric("Strike L / R", f"{m.get('strike_pattern_l', '—')} / {m.get('strike_pattern_r', '—')}")
    c5.metric("Gait Stability Index", stab.get("index", "—"))
    c6.metric("Anomalies", m.get("n_anomalies", 0))

    components.html(build_twin_html(states, height_px=height), height=height + 8)

    anomalies = states.get("anomalies") or []
    if anomalies:
        with st.expander(f"Abnormal steps detected ({len(anomalies)})", expanded=False):
            for an in anomalies[:20]:
                st.markdown(
                    f"**Step {an['step']}** ({an['foot']}) @ {an['t']:.2f}s — "
                    f"score {an['score']:.2f}  \n"
                    f"{' · '.join(an.get('reasons', []))}"
                )
            if len(anomalies) > 20:
                st.caption(f"... and {len(anomalies) - 20} more flagged in the 3D timeline (red ticks).")

    if stab:
        st.caption(stab.get("note", ""))

    if snap_png is not None:
        st.download_button(
            label="Download twin clinical snapshot (PNG)",
            data=snap_png,
            file_name=f"gaitsense_twin_{key_prefix}.png",
            mime="image/png",
            key=f"{key_prefix}_snap_dl",
        )

    for w in m["warnings"]:
        st.caption(f"Note: {w}.")
    st.caption(
        "Physics-aware foot-to-ankle twin: FSR forces calibrated to Newtons, vertical GRF "
        "and loading rate, CoP kinematics, anatomical zone load transfer, rocker-constrained "
        "ankle kinematics, gait-phase detection, and foot-strike classification. "
        f"Body mass {m.get('body_mass_kg', '—')} kg · stride assumed {m['stride_m']:.2f} m."
    )
    return states


def twin_fields_for_session(states):
    """Compact twin fields safe to store in MongoDB session records."""
    if not states:
        return {}
    out = {
        "twin_asymmetry": states.get("asymmetry"),
        "twin_stability": states.get("stability"),
        "twin_anomalies": states.get("anomalies"),
        "twin_physics": states.get("physics"),
        "twin_meta": {
            k: states["meta"][k]
            for k in (
                "steps", "cadence_spm", "speed_mps", "stride_m", "duration_s",
                "shoe_us", "foot_len_mm", "stances_l", "stances_r",
                "stability_index", "n_anomalies", "body_mass_kg",
                "peak_grf_pct_bw_l", "peak_grf_pct_bw_r",
                "strike_pattern_l", "strike_pattern_r",
            )
            if k in states.get("meta", {})
        },
    }
    b64 = states.get("snapshot_b64")
    if b64:
        out["twin_snapshot_b64"] = b64
    return out
