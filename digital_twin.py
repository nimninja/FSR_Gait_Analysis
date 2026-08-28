"""
digital_twin.py - FSR-driven foot/ankle digital twin for GaitSense.

Reconstructs a 3D replay of a recorded walk using only the 16 FSR channels
(8 per foot), then renders it as an interactive Three.js scene in Streamlit.
The twin covers the foot up to the ankle only.

Measured (FSR) vs inferred:
  * Measured: stance/swing timing, cadence, per-sensor loading, COP, GRF,
    asymmetry / step-time variability (Hausdorff gaitpdb style).
  * Inferred: sagittal pitch & roll from pressure distribution; swing path
    via min-jerk fill; stride length assumed unless overridden.

PhysioNet gaitpdb (Hausdorff) uses the same 8-sensor-per-foot @ 100 Hz
~2-minute format — useful for offline twin validation.
"""

from __future__ import annotations

import base64
import io
import json
import math

import numpy as np
from scipy.signal import savgol_filter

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

def _foot_pose(forces, fps, local_mm, orient, is_left, foot_len_mm):
    n = forces.shape[0]
    half = foot_len_mm / 2.0
    xs = local_mm[:, 0]
    ys_eff = orient * local_mm[:, 1]

    f_tot = forces.sum(axis=1)
    stance, iv = _detect_stance(f_tot, fps)

    w_safe = np.where(f_tot > 1e-6, f_tot, np.nan)
    copx = forces @ xs / w_safe
    copy = forces @ ys_eff / w_safe

    rear_mask = ys_eff <= -0.4 * half
    f_rear_frac = forces[:, rear_mask].sum(axis=1) / w_safe
    s_norm = np.clip((copy + half) / foot_len_mm, 0.0, 1.0)

    pitch = np.zeros(n)
    valid = stance & np.isfinite(s_norm)
    heel_rocker = valid & (s_norm < S_FLAT)
    pitch[heel_rocker] = PITCH_HEEL_STRIKE_DEG * (1.0 - s_norm[heel_rocker] / S_FLAT)
    fore_rocker = valid & (s_norm > S_META)
    prog = (s_norm[fore_rocker] - S_META) / (1.0 - S_META)
    heel_unloaded = np.clip(1.0 - f_rear_frac[fore_rocker] / 0.15, 0.0, 1.0)
    pitch[fore_rocker] = -PITCH_TOE_OFF_DEG * prog ** 1.15 * heel_unloaded

    ever = np.zeros(n)
    f_med = forces[:, _MED_IDX].sum(axis=1)
    f_lat = forces[:, _LAT_IDX].sum(axis=1)
    with np.errstate(invalid="ignore"):
        imb = np.where(f_tot > 1e-6, (f_med - f_lat) / np.maximum(f_tot, 1e-6), 0.0)
    ever[stance] = ROLL_MAX_DEG * np.clip(1.5 * imb[stance], -1.0, 1.0)

    lift = np.zeros(n)
    swing_lift = SWING_LIFT_FRAC * foot_len_mm
    if iv:
        first_s, _ = iv[0]
        pitch[:first_s] = pitch[first_s]
        for k in range(len(iv) - 1):
            _, e = iv[k]
            s_next, _ = iv[k + 1]
            gap = s_next - e
            if gap <= 0:
                continue
            u = (np.arange(gap) + 0.5) / gap
            th_a, th_b = pitch[e - 1], pitch[s_next]
            h = _smoothstep(u)
            pitch[e:s_next] = (
                th_a + (th_b - th_a) * h
                + SWING_CLEARANCE_BUMP_DEG * np.sin(np.pi * u) ** 2
            )
            lift[e:s_next] = swing_lift * np.sin(np.pi * u) ** 1.2
        _, last_e = iv[-1]
        if last_e < n:
            pitch[last_e:] = pitch[last_e - 1]

    w_pitch = _odd_window(0.18, fps, n)
    if w_pitch >= 5:
        pitch = savgol_filter(pitch, w_pitch, 2)
    w_roll = _odd_window(0.30, fps, n)
    if w_roll >= 5:
        ever = savgol_filter(ever, w_roll, 2)
    pitch = np.clip(pitch, -35.0, 20.0)
    ever = np.clip(ever, -ROLL_MAX_DEG, ROLL_MAX_DEG)

    roll_world = ever * (-1.0 if is_left else 1.0)

    w_meta = 1.0 / (1.0 + np.exp(pitch / 2.0))
    y_piv = (PIVOT_HEEL_FRAC + (PIVOT_META_FRAC - PIVOT_HEEL_FRAC) * w_meta) * foot_len_mm
    pvz = -y_piv

    return {
        "n": n,
        "stance": stance,
        "intervals": iv,
        "pitch": pitch,
        "roll": roll_world,
        "lift": lift,
        "pvz": pvz,
        "copx": copx,
        "copy": copy,
        "grf": np.clip(f_tot, 0.0, None),
        "sensors_mm": np.column_stack([xs, ys_eff]),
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


# Sensor index → plantar zone (heel / mid / fore / toe) for zone heatmap labels.
_ZONE_BY_SENSOR = [0, 1, 1, 1, 1, 2, 2, 3]  # 0=heel 1=mid 2=fore 3=toe
_ZONE_NAMES = ["HEEL", "MID", "FORE", "TOE"]
# Gait sub-phase codes: 0=IC 1=LR 2=MS 3=TS 4=PSw 5=Sw
_PHASE_FROM_S_NORM = (
    (0.08, 0), (0.22, 1), (0.52, 2), (0.78, 3), (1.01, 4),
)
_PHASE_LABELS = ["IC", "LR", "MS", "TS", "PSw", "Sw"]


def _phase_code_from_s_norm(s_norm, in_stance):
    if not in_stance:
        return 5
    for thr, code in _PHASE_FROM_S_NORM:
        if s_norm < thr:
            return code
    return 4


def _zone_from_s_norm(s_norm):
    if s_norm < 0.22:
        return 0
    if s_norm < 0.55:
        return 1
    if s_norm < 0.82:
        return 2
    return 3


def _compute_foot_extras(pose, forces, fps, foot_len, intervals):
    """Per-frame gait-cycle %, sub-phase, and plantar zone."""
    n = pose["n"]
    stance = pose["stance"]
    half = foot_len / 2.0
    copy = pose["copy"]
    s_norm = np.clip((copy + half) / foot_len, 0.0, 1.0)

    gcyc = np.full(n, np.nan)
    for k, (s0, _) in enumerate(intervals):
        s1 = intervals[k + 1][0] if k + 1 < len(intervals) else n
        span = max(s1 - s0, 1)
        for i in range(s0, min(s1, n)):
            gcyc[i] = 100.0 * (i - s0) / span

    gph = np.full(n, 5, dtype=np.int8)
    zone = np.zeros(n, dtype=np.int8)
    for i in range(n):
        if stance[i] and np.isfinite(s_norm[i]):
            gph[i] = _phase_code_from_s_norm(float(s_norm[i]), True)
            zone[i] = _zone_from_s_norm(float(s_norm[i]))
        else:
            gph[i] = 5
            zone[i] = 0

    return {"gcyc": np.round(gcyc, 1), "gph": gph, "zone": zone}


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

    _, iv_l0 = _detect_stance(FL.sum(axis=1), fps)
    _, iv_r0 = _detect_stance(FR.sum(axis=1), fps)
    o_l = _detect_orientation(FL, iv_l0, local_l[:, 1])
    o_r = _detect_orientation(FR, iv_r0, local_r[:, 1])
    orient = 1 if (o_l + o_r) >= 0 else -1

    left = _foot_pose(FL, fps, local_l, orient, True, foot_len)
    right = _foot_pose(FR, fps, local_r, orient, False, foot_len)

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

    left_ex = _compute_foot_extras(left, FL, fps, foot_len, left["intervals"])
    right_ex = _compute_foot_extras(right, FR, fps, foot_len, right["intervals"])
    anomalies, steps = _detect_step_anomalies(
        steps, left["intervals"], right["intervals"], fps, FL, FR, asymmetry
    )
    stability = _gait_stability_index(asymmetry, anomalies, len(steps))

    cadence = n_steps / dur * 60.0
    speed_mps = (step_mm * max(n_steps - 1, 0)) / dur / 1000.0

    fmax = float(max(np.percentile(Fg, 98), 1.0))
    grf_all = np.concatenate([left["grf"], right["grf"]])
    grfmax = float(max(np.percentile(grf_all, 98), 1.0))

    def _foot_payload(pose, forces, fwd_arr, extras):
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
        "L": _foot_payload(left, FL, fwd["L"], left_ex),
        "R": _foot_payload(right, FR, fwd["R"], right_ex),
        "grf": {
            "L": np.round(left["grf"], 1).tolist(),
            "R": np.round(right["grf"], 1).tolist(),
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

    lines = [
        f"Steps {meta['steps']}   Cadence {meta['cadence_spm']:.0f} spm",
        f"Shoe US {meta['shoe_us']:g}  ({meta['foot_len_mm']:.0f} mm)",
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
        "GaitSense Digital Twin · measured FSR summary",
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
  <div class="hudbox" id="hudTR">DIGITAL TWIN &middot; FSR REPLAY<span id="metaLine"></span></div>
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
  <div id="err">Could not load the 3D engine.<br/>An internet connection is needed
    the first time (three.js CDN).</div>
</div>
<script id="twin-data" type="application/json">__DATA_JSON__</script>
<script>
  setTimeout(function(){
    if(!window.__twinBooted){
      document.getElementById('err').style.display='flex';
    }
  }, 5000);
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const DATA = JSON.parse(document.getElementById('twin-data').textContent);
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
const rim = new THREE.DirectionalLight(0x7dd3fc, 0.85);
rim.position.set(80, 220, -520);
rig.add(rim);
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

function buildFootGeometry(mirror, scale) {
  const s = scale || 1;
  const raw = [
    [0, -140], [34, -131], [45, -102], [47, -62], [44, -24], [46, 22],
    [49, 62], [45, 97], [31, 126], [13, 139], [0, 141], [-15, 137],
    [-31, 124], [-40, 96], [-42, 64], [-35, 28], [-30, -8], [-34, -54],
    [-42, -96], [-35, -126]
  ];
  let pts = raw.map(p => new THREE.Vector2(mirror ? -p[0]*s : p[0]*s, p[1]*s));
  if (mirror) pts = pts.reverse();
  const shape = new THREE.Shape();
  shape.moveTo(pts[0].x, pts[0].y);
  shape.splineThru(pts.slice(1));
  shape.closePath();
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 44 * s, bevelEnabled: true, bevelThickness: 8 * s, bevelSize: 7 * s,
    bevelSegments: 3, curveSegments: 8, steps: 1
  });
  geo.translate(0, 0, 8 * s);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const hz = Math.min(Math.max(z / (60 * s), 0), 1);
    x *= 1 - 0.34 * hz * hz;
    y = -24*s + (y + 24*s) * (1 - 0.22 * hz * hz);
    z *= 1 - 0.55 * smoothstepf(30*s, 135*s, y);
    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  geo.rotateX(-Math.PI / 2);
  return geo;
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
      map: tex, transparent: true, opacity: 0.88, depthWrite: false,
      side: THREE.DoubleSide
    })
  );
  plane.position.y = 2.4;
  plane.renderOrder = 4;
  return { plane, cnv, ctx, img, W, H, tex, sensors: DATA.sensors[side] };
}

function updateHeatmap(hm, forces, fmax) {
  const { img, W, H, sensors, ctx, tex } = hm;
  const data = img.data;
  const halfW = FOOT_LEN * 0.21, halfH = FOOT_LEN * 0.51;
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
const meshScale = FOOT_LEN / 260;

function buildFoot(side) {
  const isL = side === 'L';
  const color = ACCENT[side];
  const root = new THREE.Group();
  const yawG = new THREE.Group();
  const rollG = new THREE.Group();
  const pivotG = new THREE.Group();
  const meshG = new THREE.Group();
  root.add(yawG); yawG.add(rollG); rollG.add(pivotG); pivotG.add(meshG);
  yawG.rotation.y = DATA.yaw[side] * D2R;

  const geo = buildFootGeometry(isL, meshScale);
  const mat = new THREE.MeshStandardMaterial({
    color: 0x2e63c9, metalness: 0.18, roughness: 0.34, transparent: true,
    opacity: 0.32, side: THREE.DoubleSide, emissive: 0x0a1e3f,
    emissiveIntensity: 0.5, depthWrite: false
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  mesh.renderOrder = 2;
  meshG.add(mesh);
  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(geo, 26),
    new THREE.LineBasicMaterial({ color: 0x60a5fa, transparent: true, opacity: 0.28 })
  );
  edges.renderOrder = 3;
  meshG.add(edges);

  const ankle = new THREE.Mesh(
    new THREE.CylinderGeometry(23 * meshScale, 28 * meshScale, 92 * meshScale, 20), mat.clone()
  );
  ankle.position.set(0, 86 * meshScale, 52 * meshScale);
  ankle.rotation.x = -0.1;
  ankle.castShadow = true;
  ankle.renderOrder = 2;
  meshG.add(ankle);
  const cuff = new THREE.Mesh(
    new THREE.TorusGeometry(27 * meshScale, 3 * meshScale, 10, 26).rotateX(Math.PI / 2),
    new THREE.MeshBasicMaterial({ color: color, transparent: true, opacity: 0.85 })
  );
  cuff.position.set(0, 128 * meshScale, 48 * meshScale);
  cuff.renderOrder = 3;
  meshG.add(cuff);

  const hm = makeHeatmap(side);
  meshG.add(hm.plane);

  const cop = new THREE.Mesh(
    new THREE.SphereGeometry(7 * meshScale, 16, 12),
    new THREE.MeshBasicMaterial({ color: color })
  );
  cop.position.y = 5;
  cop.renderOrder = 5;
  meshG.add(cop);

  const arrow = new THREE.ArrowHelper(
    new THREE.Vector3(0, 1, 0), new THREE.Vector3(), 100, color, 24, 11
  );
  scene.add(arrow);

  scene.add(root);
  feet[side] = { root, rollG, pivotG, meshG, hm, mesh, cop, arrow, d: DATA[side] };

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

function fmt(v, d=2) { return (v == null || Number.isNaN(v)) ? '—' : Number(v).toFixed(d); }

el('metaLine').innerHTML =
  DATA.meta.steps + ' steps &middot; ' + DATA.meta.cadence_spm + ' spm &middot; ~' +
  DATA.meta.speed_mps + ' m/s<br/>US ' + DATA.meta.shoe_us + ' · stride assumed ' +
  DATA.meta.stride_m + ' m';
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
      F.hm.plane.visible = stance || forces.some(v => v > 1);
    }

    const cxOK = d.cx[i0] != null && d.cx[i1] != null;
    if (stance && cxOK) {
      F.cop.visible = true;
      const cpx = lerpArr(d.cx, i0, i1, a), cpy = lerpArr(d.cy, i0, i1, a);
      F.cop.position.set(cpx, 4, -cpy);
      F.cop.getWorldPosition(tmpV);
      const g = Math.min(lerpArr(DATA.grf[side], i0, i1, a) / DATA.grfmax, 1);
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
      (Math.min(lerpArr(DATA.grf[side], i0, i1, a) / DATA.grfmax, 1) * 100) + '%';
  }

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
</script>
</body>
</html>
"""


def build_twin_html(states, height_px=640):
    data_json = json.dumps(states, separators=(",", ":")).replace("</", "<\\/")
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

    c_shoe, c_stride, _ = st.columns([1, 1, 2])
    with c_shoe:
        shoe_val = st.select_slider(
            "Shoe size (US men)",
            options=[5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 13],
            value=float(shoe_us) if shoe_us is not None else DEFAULT_SHOE_US,
            key=f"{key_prefix}_shoe",
            help="Scales the 3D foot mesh and sensor layout to foot length.",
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
        states = reconstruct_walk(df, stride_m=stride_val, shoe_us=shoe_val)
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
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Steps", m["steps"])
    c2.metric("Cadence", f"{m['cadence_spm']:.0f} spm")
    c3.metric("Gait Stability Index", stab.get("index", "—"))
    c4.metric("Step-time CV", f"{a['step_time_cv_pct']:.1f}%")
    c5.metric("Anomalies", m.get("n_anomalies", 0))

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
        "Foot-to-ankle twin from 8-FSR arrays: stance/swing, cadence, pressure heatmap, "
        "CoP, gait-cycle phases, anomaly flags, and Gait Stability Index from measured "
        f"variability. Stride assumed at {m['stride_m']:.2f} m."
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
        "twin_meta": {
            k: states["meta"][k]
            for k in (
                "steps", "cadence_spm", "speed_mps", "stride_m", "duration_s",
                "shoe_us", "foot_len_mm", "stances_l", "stances_r",
                "stability_index", "n_anomalies",
            )
            if k in states.get("meta", {})
        },
    }
    b64 = states.get("snapshot_b64")
    if b64:
        out["twin_snapshot_b64"] = b64
    return out
