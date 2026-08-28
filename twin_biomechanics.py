"""
twin_biomechanics.py — Physics-aware foot model for 8-FSR insole gait analysis.

Maps raw FSR arrays to calibrated forces (N), center-of-pressure kinematics,
plantar load transfer, gait-phase estimation, and ankle-foot kinematics
constrained by rocker mechanics and inverted-pendulum moments.

References: Winter (2009) gait analysis; Perry & Burnfield rocker phases;
Hausdorff / gaitpdb 8-sensor plantar format.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import savgol_filter

G = 9.80665
DEFAULT_BODY_MASS_KG = 70.0

# Sensor index → plantar zone: 0=heel 1=mid 2=fore 3=toe
ZONE_BY_SENSOR = (0, 1, 1, 1, 1, 2, 2, 3)
ZONE_NAMES = ("HEEL", "MID", "FORE", "TOE")

# Approximate contact area per zone (mm²) for pressure = force / area
ZONE_CONTACT_MM2 = (1800.0, 3200.0, 2800.0, 1200.0)

# Rear / fore sensor masks (by index) for strike classification
HEEL_SENSORS = (0, 1, 2)
FORE_SENSORS = (5, 6, 7)

# Ankle height above sole (m) for moment arm — foot-to-ankle twin only
ANKLE_HEIGHT_M = 0.10
COM_HEIGHT_M = 1.02  # approximate whole-body COM for IPM roll coupling

PHASE_LABELS = ("IC", "LR", "MS", "TS", "PSw", "Sw")
STRIKE_LABELS = ("heel", "midfoot", "forefoot", "unknown")


def _odd_window(seconds: float, fps: int, n: int) -> int:
    w = int(round(seconds * fps))
    w = max(5, w | 1)
    if w >= n:
        w = max(3, (n - 1) | 1) if n > 3 else 0
    return w


def _smooth_deriv(y: np.ndarray, fps: float, smooth_s: float = 0.06) -> np.ndarray:
    """First time derivative (units per second) with light smoothing."""
    n = len(y)
    if n < 3:
        return np.zeros(n)
    w = _odd_window(smooth_s, int(fps), n)
    ys = y.copy()
    if w >= 5:
        ys = savgol_filter(ys, w, 2)
    return np.gradient(ys, 1.0 / fps)


def calibrate_fsr_to_newtons(
    forces_l: np.ndarray,
    forces_r: np.ndarray,
    body_mass_kg: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Scale raw FSR units → Newtons using body-weight constraint.

    During walking, the 95th-percentile combined plantar load is matched to
    body weight (both feet). Single-foot peaks typically reach ~1.1–1.2× BW/2.
    """
    bw = body_mass_kg * G
    f_l = forces_l.sum(axis=1)
    f_r = forces_r.sum(axis=1)
    f_tot = f_l + f_r
    pos = f_tot[f_tot > 1e-3]
    if pos.size < 10:
        scale = 1.0
    else:
        ref = float(np.percentile(pos, 95))
        scale = bw / ref if ref > 1e-6 else 1.0
    return forces_l * scale, forces_r * scale, scale


def zone_forces(forces: np.ndarray) -> np.ndarray:
    """Per-frame force (N) in each anatomical zone, shape (n, 4)."""
    n = forces.shape[0]
    out = np.zeros((n, 4))
    for si, zi in enumerate(ZONE_BY_SENSOR):
        out[:, zi] += forces[:, si]
    return out


def zone_pressures(zone_f: np.ndarray) -> np.ndarray:
    """kPa from zone force and nominal contact area."""
    areas = np.array(ZONE_CONTACT_MM2, dtype=float)
    return zone_f / areas * 1000.0  # N/mm² → kPa


def cop_weighted(forces: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = forces.sum(axis=1)
    w_safe = np.where(w > 1e-6, w, np.nan)
    cx = forces @ xs / w_safe
    cy = forces @ ys / w_safe
    return cx, cy


def cop_kinematics(
    cx: np.ndarray,
    cy: np.ndarray,
    stance: np.ndarray,
    fps: float,
) -> dict[str, np.ndarray]:
    """CoP velocity, acceleration, speed, and path metrics (mm, mm/s, mm/s²)."""
    n = len(cx)
    vx = np.zeros(n)
    vy = np.zeros(n)
    ax = np.zeros(n)
    ay = np.zeros(n)
    speed = np.zeros(n)

    valid = stance & np.isfinite(cx) & np.isfinite(cy)
    if valid.sum() < 5:
        return {"vx": vx, "vy": vy, "ax": ax, "ay": ay, "speed": speed}

    cx_f = np.where(valid, cx, np.nan)
    cy_f = np.where(valid, cy, np.nan)
    # Fill short swing gaps for continuity of derivative only within stance islands
    vx = _smooth_deriv(np.nan_to_num(cx_f, nan=0.0), fps)
    vy = _smooth_deriv(np.nan_to_num(cy_f, nan=0.0), fps)
    ax = _smooth_deriv(vx, fps)
    ay = _smooth_deriv(vy, fps)
    speed = np.hypot(vx, vy)
    vx[~valid] = 0.0
    vy[~valid] = 0.0
    ax[~valid] = 0.0
    ay[~valid] = 0.0
    speed[~valid] = 0.0
    return {"vx": vx, "vy": vy, "ax": ax, "ay": ay, "speed": speed}


def grf_dynamics(
    grf_n: np.ndarray,
    stance: np.ndarray,
    fps: float,
    body_mass_kg: float,
) -> dict[str, np.ndarray]:
    """Vertical GRF dynamics: rate, %BW, impulse density."""
    bw = body_mass_kg * G
    rate = _smooth_deriv(grf_n, fps)
    pct_bw = np.where(bw > 0, grf_n / bw * 100.0, 0.0)
    return {
        "grf_n": grf_n,
        "grf_rate": rate,
        "grf_pct_bw": pct_bw,
        "bw_n": np.full_like(grf_n, bw),
    }


def _stance_fraction(i: int, intervals: list[tuple[int, int]]) -> float:
    for s, e in intervals:
        if s <= i < e:
            span = max(e - s, 1)
            return (i - s) / span
    return 0.0


def detect_gait_phases(
    stance: np.ndarray,
    grf_pct: np.ndarray,
    grf_rate: np.ndarray,
    cop_ap_norm: np.ndarray,
    heel_frac: np.ndarray,
    fore_frac: np.ndarray,
    intervals: list[tuple[int, int]],
) -> np.ndarray:
    """
    Physics-informed gait sub-phases (0=IC … 5=Sw).

    Combines load-rate transients, normalized GRF envelope, and AP load
    transfer (heel → forefoot) rather than time-only bucketing.
    """
    n = len(stance)
    gph = np.full(n, 5, dtype=np.int8)
    for i in range(n):
        if not stance[i]:
            continue
        sf = _stance_fraction(i, intervals)
        g = grf_pct[i] if np.isfinite(grf_pct[i]) else 0.0
        dr = grf_rate[i] if np.isfinite(grf_rate[i]) else 0.0
        ap = cop_ap_norm[i] if np.isfinite(cop_ap_norm[i]) else 0.5
        hf = heel_frac[i] if np.isfinite(heel_frac[i]) else 0.0
        ff = fore_frac[i] if np.isfinite(fore_frac[i]) else 0.0

        # Impact / initial contact — rapid loading + posterior CoP
        if sf < 0.08 and dr > 80.0 and hf > 0.25:
            gph[i] = 0
        # Loading response — load acceptance, CoP advancing from heel
        elif sf < 0.18 and ap < 0.42 and g < 95.0:
            gph[i] = 1
        # Midstance — near-peak GRF, CoP traversing midfoot
        elif g > 55.0 and 0.30 <= ap <= 0.68 and ff < 0.55:
            gph[i] = 2
        # Terminal stance — body passing over foot, GRF declining
        elif ap > 0.52 and g > 25.0 and ff < 0.62:
            gph[i] = 3
        # Pre-swing — forefoot push-off, rapid unload
        elif ff > 0.38 and (g < 45.0 or dr < -120.0 or sf > 0.55):
            gph[i] = 4
        else:
            # Fallback: Winter stance-time proportions
            if sf < 0.02:
                gph[i] = 0
            elif sf < 0.12:
                gph[i] = 1
            elif sf < 0.31:
                gph[i] = 2
            elif sf < 0.50:
                gph[i] = 3
            elif sf < 0.62:
                gph[i] = 4
            else:
                gph[i] = 3
    return gph


def identify_foot_strike(
    forces: np.ndarray,
    ys_mm: np.ndarray,
    intervals: list[tuple[int, int]],
    fps: float,
    window_ms: float = 50.0,
) -> list[dict[str, Any]]:
    """Classify heel / midfoot / forefoot strike per stance from early loading."""
    w = max(1, int(window_ms * fps / 1000.0))
    strikes = []
    for k, (s, e) in enumerate(intervals):
        seg_end = min(s + w, e)
        if seg_end <= s:
            continue
        seg = forces[s:seg_end]
        tot = seg.sum()
        if tot < 1e-6:
            strikes.append({"stance": k + 1, "pattern": "unknown", "heel_pct": 0, "fore_pct": 0})
            continue
        heel = seg[:, list(HEEL_SENSORS)].sum()
        fore = seg[:, list(FORE_SENSORS)].sum()
        hp = float(heel / tot * 100.0)
        fp = float(fore / tot * 100.0)
        if hp >= 42.0 and fp < 28.0:
            pat = "heel"
        elif fp >= 42.0 and hp < 28.0:
            pat = "forefoot"
        elif abs(hp - fp) < 18.0:
            pat = "midfoot"
        elif hp > fp:
            pat = "heel"
        else:
            pat = "forefoot"
        strikes.append({
            "stance": k + 1,
            "pattern": pat,
            "heel_pct": round(hp, 1),
            "fore_pct": round(fp, 1),
            "t_hs": round(s / fps, 3),
        })
    return strikes


def derive_ankle_kinematics(
    stance: np.ndarray,
    intervals: list[tuple[int, int]],
    heel_frac: np.ndarray,
    fore_frac: np.ndarray,
    cop_ap_norm: np.ndarray,
    grf_pct: np.ndarray,
    cop_ml_mm: np.ndarray,
    foot_len_mm: float,
    fps: float,
    is_left: bool,
    pitch_heel_deg: float = 14.0,
    pitch_toe_deg: float = 26.0,
    roll_max_deg: float = 6.0,
) -> dict[str, np.ndarray]:
    """
    Ankle-foot pitch/roll from rocker mechanics + inverted-pendulum moment.

    Pitch follows heel → flat → forefoot rocker sequence driven by zone
    load transfer. Roll couples mediolateral CoP offset to eversion/inversion.
    """
    n = len(stance)
    pitch = np.zeros(n)
    roll = np.zeros(n)

    for i in range(n):
        if not stance[i]:
            continue
        sf = _stance_fraction(i, intervals)
        hf = heel_frac[i] if np.isfinite(heel_frac[i]) else 0.0
        ff = fore_frac[i] if np.isfinite(fore_frac[i]) else 0.0
        ap = cop_ap_norm[i] if np.isfinite(cop_ap_norm[i]) else 0.5

        # Heel rocker (dorsiflexed at IC/LR)
        if sf < 0.22 and hf > 0.15:
            pitch[i] = pitch_heel_deg * min(hf / 0.55, 1.0) * (1.0 - sf / 0.22)
        # Forefoot rocker (plantarflexed push-off)
        elif sf > 0.45 and ff > 0.20:
            prog = min((sf - 0.45) / 0.25, 1.0) * min(ff / 0.50, 1.0)
            heel_unload = max(0.0, 1.0 - hf / 0.18)
            pitch[i] = -pitch_toe_deg * prog * heel_unload
        # Midstance: slight flat-foot alignment from CoP position
        elif 0.25 <= ap <= 0.65:
            pitch[i] = pitch_heel_deg * 0.08 * (0.5 - ap)

        # Inverted-pendulum roll from ML CoP offset (mm → deg)
        if np.isfinite(cop_ml_mm[i]):
            ml_norm = np.clip(cop_ml_mm[i] / (foot_len_mm * 0.12), -1.5, 1.5)
            roll[i] = roll_max_deg * math.tanh(ml_norm * 1.2)

    sign = -1.0 if is_left else 1.0
    roll_world = roll * sign

    w_p = _odd_window(0.18, int(fps), n)
    if w_p >= 5:
        pitch = savgol_filter(pitch, w_p, 2)
    w_r = _odd_window(0.28, int(fps), n)
    if w_r >= 5:
        roll_world = savgol_filter(roll_world, w_r, 2)

    pitch = np.clip(pitch, -35.0, 20.0)
    roll_world = np.clip(roll_world, -roll_max_deg, roll_max_deg)

    # Pivot migrates heel → metatarsal heads with rocker phase (mm)
    w_meta = 1.0 / (1.0 + np.exp(pitch / 2.0))
    pivot_y = (-0.42 + (0.26 - (-0.42)) * w_meta) * foot_len_mm
    pvz = -pivot_y

    return {"pitch": pitch, "roll": roll_world, "pvz": pvz}


def ankle_moment_nm(grf_n: np.ndarray, cop_ap_mm: np.ndarray, foot_len_mm: float) -> np.ndarray:
    """Sagittal ankle moment ≈ GRF × AP moment arm (simplified, N·m)."""
    # CoP anterior to ankle (~heel) creates plantarflexion moment
    arm_m = (cop_ap_mm / 1000.0) - ANKLE_HEIGHT_M * 0.15
    return grf_n * arm_m


def per_step_impulse(grf_n: np.ndarray, intervals: list[tuple[int, int]], fps: float) -> list[float]:
    dt = 1.0 / fps
    out = []
    for s, e in intervals:
        out.append(float(np.sum(grf_n[s:e]) * dt))
    return out


def build_foot_physics(
    forces_n: np.ndarray,
    sensor_mm: np.ndarray,
    orient: int,
    stance: np.ndarray,
    intervals: list[tuple[int, int]],
    fps: float,
    foot_len_mm: float,
    body_mass_kg: float,
    is_left: bool,
) -> dict[str, Any]:
    """
    Full per-foot biomechanical state timeline from calibrated 8-FSR forces.
    """
    n = forces_n.shape[0]
    xs = sensor_mm[:, 0]
    ys = orient * sensor_mm[:, 1]
    half = foot_len_mm / 2.0

    grf = np.clip(forces_n.sum(axis=1), 0.0, None)
    grf_dyn = grf_dynamics(grf, stance, fps, body_mass_kg)

    cx, cy = cop_weighted(forces_n, xs, ys)
    cop_kin = cop_kinematics(cx, cy, stance, fps)

    zf = zone_forces(forces_n)
    zp = zone_pressures(zf)
    w_safe = np.where(grf > 1e-6, grf, np.nan)
    heel_frac = zf[:, 0] / w_safe
    fore_frac = (zf[:, 2] + zf[:, 3]) / w_safe
    cop_ap_norm = np.clip((cy + half) / foot_len_mm, 0.0, 1.0)

    gph = detect_gait_phases(
        stance,
        grf_dyn["grf_pct_bw"],
        grf_dyn["grf_rate"],
        cop_ap_norm,
        heel_frac,
        fore_frac,
        intervals,
    )

    zone_code = np.zeros(n, dtype=np.int8)
    for i in range(n):
        if stance[i] and np.isfinite(cop_ap_norm[i]):
            ap = cop_ap_norm[i]
            if ap < 0.22:
                zone_code[i] = 0
            elif ap < 0.55:
                zone_code[i] = 1
            elif ap < 0.82:
                zone_code[i] = 2
            else:
                zone_code[i] = 3

    kin = derive_ankle_kinematics(
        stance, intervals, heel_frac, fore_frac, cop_ap_norm,
        grf_dyn["grf_pct_bw"], cx, foot_len_mm, fps, is_left,
    )
    moment = ankle_moment_nm(grf, cy, foot_len_mm)
    strikes = identify_foot_strike(forces_n, ys, intervals, fps)
    impulses = per_step_impulse(grf, intervals, fps)

    gcyc = np.full(n, np.nan)
    for k, (s0, _) in enumerate(intervals):
        s1 = intervals[k + 1][0] if k + 1 < len(intervals) else n
        span = max(s1 - s0, 1)
        for i in range(s0, min(s1, n)):
            gcyc[i] = 100.0 * (i - s0) / span

    return {
        "grf_n": grf,
        "grf_rate": grf_dyn["grf_rate"],
        "grf_pct_bw": grf_dyn["grf_pct_bw"],
        "copx": cx,
        "copy": cy,
        "cop_vx": cop_kin["vx"],
        "cop_vy": cop_kin["vy"],
        "cop_speed": cop_kin["speed"],
        "zone_force": zf,
        "zone_pressure_kpa": zp,
        "heel_frac": heel_frac,
        "fore_frac": fore_frac,
        "cop_ap_norm": cop_ap_norm,
        "ankle_moment": moment,
        "pitch": kin["pitch"],
        "roll": kin["roll"],
        "pvz": kin["pvz"],
        "gph": gph,
        "zone": zone_code,
        "gcyc": gcyc,
        "strikes": strikes,
        "impulses_ns": impulses,
    }


def summarize_session_physics(
    phys_l: dict,
    phys_r: dict,
    body_mass_kg: float,
) -> dict[str, Any]:
    """Session-level physiological metrics for HUD / Streamlit."""
    bw = body_mass_kg * G

    def peak_bw(grf_pct, stance_mask):
        v = grf_pct[stance_mask]
        return float(np.max(v)) if v.size else 0.0

    def mean_loading_rate(rate, stance_mask):
        v = rate[stance_mask & (rate > 0)]
        return float(np.mean(v)) if v.size else 0.0

    st_l = phys_l["grf_n"] > 1.0
    st_r = phys_r["grf_n"] > 1.0

    def dominant_strike(strikes):
        if not strikes:
            return "unknown"
        counts: dict[str, int] = {}
        for s in strikes:
            p = s.get("pattern", "unknown")
            counts[p] = counts.get(p, 0) + 1
        return max(counts, key=counts.get)

    return {
        "body_mass_kg": body_mass_kg,
        "body_weight_n": round(bw, 1),
        "peak_grf_pct_bw_l": round(peak_bw(phys_l["grf_pct_bw"], st_l), 1),
        "peak_grf_pct_bw_r": round(peak_bw(phys_r["grf_pct_bw"], st_r), 1),
        "mean_loading_rate_l": round(mean_loading_rate(phys_l["grf_rate"], st_l), 0),
        "mean_loading_rate_r": round(mean_loading_rate(phys_r["grf_rate"], st_r), 0),
        "strike_pattern_l": dominant_strike(phys_l["strikes"]),
        "strike_pattern_r": dominant_strike(phys_r["strikes"]),
        "mean_cop_speed_l": round(float(np.mean(phys_l["cop_speed"][st_l])) if st_l.any() else 0, 1),
        "mean_cop_speed_r": round(float(np.mean(phys_r["cop_speed"][st_r])) if st_r.any() else 0, 1),
    }
