"""
digital_twin.py - FSR-driven foot/ankle digital twin for GaitSense.

Reconstructs a 3D replay of a recorded walk (e.g. the 2-minute walk) using only
the 16 FSR channels (8 per foot), then renders it as an interactive Three.js
scene embedded in Streamlit. The twin covers the foot up to the ankle only,
since plantar FSRs are the sole sensing modality.

Approach (literature-backed, FSR-only):
  * Per-foot COP from the force-weighted mean of sensor coordinates
    (weighted-mean insole COP estimation; Sensors 2018, 18(2):421).
  * Stance/swing segmentation from total per-foot force with hysteresis
    thresholds + minimum-duration cleanup (standard FSR gait-phase detection).
  * Sagittal foot attitude inferred from the anterior-posterior load
    distribution: heel-dominant load => toe-up landing (heel rocker), spread
    load => foot flat, forefoot-dominant load => heel rise (forefoot rocker).
    This mirrors FSR-only kinetic/kinematic estimation pipelines
    (e.g. IEEE JBHI 2024 ankle-moment-from-8-FSR; PMC8986131 GRF/CoP from
    six uncalibrated FSRs).
  * Inversion/eversion (roll) from the medial-lateral load imbalance.
  * Swing phase is not observable with FSRs, so it is filled with a
    biomechanically plausible minimum-jerk trajectory between the detected
    toe-off pose and the next detected heel strike (as done for the
    unobservable segments in digital-twin gait frameworks).
  * Forward progression: each detected heel strike advances the foot by half
    the assumed stride length (FSRs cannot measure step length; the assumed
    stride is reported in the UI). Timing, cadence, stance/swing and loading
    are all real measured data.

Coordinate conventions:
  Sensor grid units: foot spans -800..+800 (heel -> toe) = 1600 units, mapped
  to a 250 mm foot => 1 unit = 0.15625 mm.
  World (three.js, y-up): x = walker's right, y = up, z = backward
  (the twin walks toward -z). Anatomical anterior (+y in sensor space) maps
  to world -z.
"""

import json
import math

import numpy as np
from scipy.signal import savgol_filter

# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

# Global sensor coordinates in sensor units (from the hardware layout).
SENSOR_XY_LEFT = [
    (-500, -800), (-700, -400), (-300, -400), (-700, 0),
    (-300, 0), (-700, 400), (-300, 400), (-500, 800),
]
SENSOR_XY_RIGHT = [
    (500, -800), (700, -400), (300, -400), (700, 0),
    (300, 0), (700, 400), (300, 400), (500, 800),
]

FOOT_LENGTH_MM = 250.0
UNIT_TO_MM = FOOT_LENGTH_MM / 1600.0          # 0.15625 mm per sensor unit
FOOT_HALF_LEN_MM = FOOT_LENGTH_MM / 2.0       # 125 mm

# Sensor-order zone indices (same for both feet):
#   idx 0 = heel center, idx 7 = toe center,
#   idx 1,3,5 = outer (lateral) column, idx 2,4,6 = inner (medial) column.
_LAT_IDX = [1, 3, 5]
_MED_IDX = [2, 4, 6]

# Kinematic model constants
PITCH_HEEL_STRIKE_DEG = 14.0     # toe-up at initial contact
PITCH_TOE_OFF_DEG = 26.0         # heel-rise magnitude at push-off (toe-down)
S_FLAT = 0.32                    # normalized COP-Y where heel rocker ends
S_META = 0.60                    # normalized COP-Y where forefoot rocker starts
ROLL_MAX_DEG = 6.0               # max inversion/eversion shown
SWING_LIFT_MM = 95.0             # peak foot lift during swing
SWING_CLEARANCE_BUMP_DEG = 5.0   # extra mid-swing dorsiflexion for toe clearance
PIVOT_HEEL_Y_MM = -105.0         # heel-rocker pivot (anatomical y, heel at -125)
PIVOT_META_Y_MM = 65.0           # forefoot-rocker pivot (metatarsal line)

DEFAULT_STRIDE_M = 1.20          # assumed stride length (not measurable by FSRs)
DEFAULT_OUT_FPS = 50             # twin timeline resolution
FOOT_LATERAL_OFFSET_MM = 65.0    # half of step width
TOE_OUT_DEG = 7.0

MIN_STANCE_S = 0.15
MIN_SWING_S = 0.12


class TwinError(ValueError):
    """Raised when a digital twin cannot be reconstructed from the data."""


def _local_sensor_mm(coords, center_x_units):
    """Sensor coords -> per-foot local frame in mm (x lateral, y anterior)."""
    return np.array(
        [((x - center_x_units) * UNIT_TO_MM, y * UNIT_TO_MM) for x, y in coords],
        dtype=float,
    )


LOCAL_MM_LEFT = _local_sensor_mm(SENSOR_XY_LEFT, -500)
LOCAL_MM_RIGHT = _local_sensor_mm(SENSOR_XY_RIGHT, 500)


# --------------------------------------------------------------------------
# Signal helpers
# --------------------------------------------------------------------------

def _intervals_from_bool(mask):
    """[(start, end), ...] half-open index intervals where mask is True."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    d = np.diff(m.astype(np.int8), prepend=0, append=0)
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def _detect_stance(f_tot, fps):
    """Hysteresis stance detection on total per-foot force, with cleanup."""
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
    # Merge stances separated by a too-short swing.
    min_swing = max(1, int(MIN_SWING_S * fps))
    merged = []
    for s, e in iv:
        if merged and s - merged[-1][1] < min_swing:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    # Drop too-short stances.
    min_stance = max(1, int(MIN_STANCE_S * fps))
    iv = [(s, e) for s, e in merged if e - s >= min_stance]

    stance = np.zeros(n, dtype=bool)
    for s, e in iv:
        stance[s:e] = True
    return stance, iv


def _detect_orientation(forces, intervals, ys_mm):
    """
    +1 if anterior (toe) is at +y in the sensor layout, -1 if the file is
    flipped. Uses the COP-Y progression within each stance (COP must travel
    heel -> toe).
    """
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
    w = max(5, w | 1)  # odd, >= 5
    if w >= n:
        w = max(3, (n - 1) | 1) if n > 3 else 0
    return w


# --------------------------------------------------------------------------
# Per-foot pose reconstruction
# --------------------------------------------------------------------------

def _foot_pose(forces, fps, local_mm, orient, is_left):
    """
    Reconstruct one foot's pose timeline from its 8 force channels.

    Returns dict of per-frame arrays plus stance intervals. Angles in degrees
    (pitch: + = toe up), distances in mm.
    """
    n = forces.shape[0]
    xs = local_mm[:, 0]
    ys_eff = orient * local_mm[:, 1]   # canonical: heel at -125, toe at +125

    f_tot = forces.sum(axis=1)
    stance, iv = _detect_stance(f_tot, fps)

    w_safe = np.where(f_tot > 1e-6, f_tot, np.nan)
    copx = forces @ xs / w_safe
    copy = forces @ ys_eff / w_safe

    rear_mask = ys_eff <= -50.0
    f_rear_frac = forces[:, rear_mask].sum(axis=1) / w_safe

    s_norm = np.clip((copy + FOOT_HALF_LEN_MM) / FOOT_LENGTH_MM, 0.0, 1.0)

    # --- stance pitch from the two rockers ---
    pitch = np.zeros(n)
    valid = stance & np.isfinite(s_norm)
    heel_rocker = valid & (s_norm < S_FLAT)
    pitch[heel_rocker] = PITCH_HEEL_STRIKE_DEG * (1.0 - s_norm[heel_rocker] / S_FLAT)
    fore_rocker = valid & (s_norm > S_META)
    prog = (s_norm[fore_rocker] - S_META) / (1.0 - S_META)
    heel_unloaded = np.clip(1.0 - f_rear_frac[fore_rocker] / 0.15, 0.0, 1.0)
    pitch[fore_rocker] = -PITCH_TOE_OFF_DEG * prog ** 1.15 * heel_unloaded

    # --- stance roll (eversion + when medial column loaded) ---
    ever = np.zeros(n)
    f_med = forces[:, _MED_IDX].sum(axis=1)
    f_lat = forces[:, _LAT_IDX].sum(axis=1)
    with np.errstate(invalid="ignore"):
        imb = np.where(f_tot > 1e-6, (f_med - f_lat) / np.maximum(f_tot, 1e-6), 0.0)
    ever[stance] = ROLL_MAX_DEG * np.clip(1.5 * imb[stance], -1.0, 1.0)

    lift = np.zeros(n)

    # --- fill swing gaps and lead-in/tail ---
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
            th_a = pitch[e - 1]
            th_b = pitch[s_next]
            h = _smoothstep(u)
            pitch[e:s_next] = (
                th_a + (th_b - th_a) * h
                + SWING_CLEARANCE_BUMP_DEG * np.sin(np.pi * u) ** 2
            )
            lift[e:s_next] = SWING_LIFT_MM * np.sin(np.pi * u) ** 1.2
        _, last_e = iv[-1]
        if last_e < n:
            pitch[last_e:] = pitch[last_e - 1]

    # --- smooth ---
    w_pitch = _odd_window(0.18, fps, n)
    if w_pitch >= 5:
        pitch = savgol_filter(pitch, w_pitch, 2)
    w_roll = _odd_window(0.30, fps, n)
    if w_roll >= 5:
        ever = savgol_filter(ever, w_roll, 2)
    pitch = np.clip(pitch, -35.0, 20.0)
    ever = np.clip(ever, -ROLL_MAX_DEG, ROLL_MAX_DEG)

    # World roll (three.js rotation.z: + raises the walker's right (+x) side).
    # Eversion lowers the medial side: left medial = local +x, right = local -x.
    roll_world = ever * (-1.0 if is_left else 1.0)

    # Pitch pivot: heel point while toe-up, metatarsal line while heel-up.
    # Sigmoid blend keeps it continuous (near 0 deg the pivot has no effect).
    w_meta = 1.0 / (1.0 + np.exp(pitch / 2.0))
    y_piv = PIVOT_HEEL_Y_MM + (PIVOT_META_Y_MM - PIVOT_HEEL_Y_MM) * w_meta
    pvz = -y_piv  # anatomical y -> world z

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
    """
    Assign a forward (progression) position to every stance via the global
    heel-strike sequence, then build per-foot forward timelines with
    minimum-jerk swing transport between consecutive plants.
    """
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
    return fwd, len(events)


# --------------------------------------------------------------------------
# Walk reconstruction (public)
# --------------------------------------------------------------------------

def reconstruct_walk(df, out_fps=DEFAULT_OUT_FPS, stride_m=DEFAULT_STRIDE_M):
    """
    Build the digital-twin state timeline from a gait dataframe whose first
    17 positional columns are [time_s, L1..L8, R1..R8] (extra columns are
    ignored). Works with both `calculate_COP` output and the live raw merge.

    Returns a JSON-serializable dict of per-frame pose/force arrays + metadata.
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

    fps = int(out_fps)
    n = int(dur * fps) + 1
    tg = np.arange(n) / fps
    Fg = np.empty((n, 16))
    for j in range(16):
        Fg[:, j] = np.interp(tg, t, F[:, j])

    FL, FR = Fg[:, :8], Fg[:, 8:]

    # Orientation auto-detect (pooled over both feet's stances).
    _, iv_l0 = _detect_stance(FL.sum(axis=1), fps)
    _, iv_r0 = _detect_stance(FR.sum(axis=1), fps)
    o_l = _detect_orientation(FL, iv_l0, LOCAL_MM_LEFT[:, 1])
    o_r = _detect_orientation(FR, iv_r0, LOCAL_MM_RIGHT[:, 1])
    orient = 1 if (o_l + o_r) >= 0 else -1

    left = _foot_pose(FL, fps, LOCAL_MM_LEFT, orient, is_left=True)
    right = _foot_pose(FR, fps, LOCAL_MM_RIGHT, orient, is_left=False)

    step_mm = stride_m * 1000.0 / 2.0
    fwd, n_steps = _forward_positions(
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

    cadence = n_steps / dur * 60.0
    speed_mps = (step_mm * max(n_steps - 1, 0)) / dur / 1000.0

    fmax = float(max(np.percentile(Fg, 98), 1.0))
    grf_all = np.concatenate([left["grf"], right["grf"]])
    grfmax = float(max(np.percentile(grf_all, 98), 1.0))

    def _foot_payload(pose, forces, fwd_arr):
        stance = pose["stance"]
        cx, cy = pose["copx"], pose["copy"]
        show = stance & np.isfinite(cx) & np.isfinite(cy)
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
        }

    states = {
        "fps": fps,
        "n": n,
        "dur": round(dur, 2),
        "lat": {"L": -FOOT_LATERAL_OFFSET_MM, "R": FOOT_LATERAL_OFFSET_MM},
        "yaw": {"L": TOE_OUT_DEG, "R": -TOE_OUT_DEG},
        "sensors": {
            "L": np.round(left["sensors_mm"], 1).tolist(),
            "R": np.round(right["sensors_mm"], 1).tolist(),
        },
        "fmax": round(fmax, 1),
        "grfmax": round(grfmax, 1),
        "L": _foot_payload(left, FL, fwd["L"]),
        "R": _foot_payload(right, FR, fwd["R"]),
        "grf": {
            "L": np.round(left["grf"], 1).tolist(),
            "R": np.round(right["grf"], 1).tolist(),
        },
        "meta": {
            "steps": int(n_steps),
            "cadence_spm": round(cadence, 1),
            "speed_mps": round(speed_mps, 2),
            "stride_m": round(stride_m, 2),
            "duration_s": round(dur, 1),
            "stances_l": len(left["intervals"]),
            "stances_r": len(right["intervals"]),
            "flipped": orient == -1,
            "warnings": warnings,
        },
    }
    return states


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
  #wrap { position:relative; width:100%; height:__HEIGHT_PX__px; background:#0e0e0e;
          border:1px solid #1e3a5f; border-radius:16px; overflow:hidden; }
  #c { width:100%; height:100%; display:block; }
  .hudbox { position:absolute; background:rgba(15,27,45,0.82); border:1px solid #1e3a5f;
            border-radius:12px; padding:10px 14px; color:#cbd5e1; font-size:12px;
            backdrop-filter:blur(6px); pointer-events:none; }
  #hudTL { top:12px; left:12px; min-width:170px; }
  #tTime { font-size:20px; font-weight:800; color:#7eb8f7; font-variant-numeric:tabular-nums; }
  .ph { display:flex; align-items:center; gap:6px; margin-top:6px; }
  .ph b { width:56px; font-size:11px; letter-spacing:0.5px; }
  .dot { width:9px; height:9px; border-radius:50%; display:inline-block; }
  .bar { flex:1; height:7px; background:#0e1a2c; border-radius:4px; overflow:hidden; min-width:70px; }
  .bar i { display:block; height:100%; width:0%; border-radius:4px; transition:none; }
  #hudTR { top:12px; right:12px; text-align:right; letter-spacing:2px; font-size:10px;
           color:#60a5fa; font-weight:700; }
  #metaLine { display:block; margin-top:4px; letter-spacing:0.3px; color:#94a3b8;
              font-weight:500; font-size:11px; }
  #ctrl { position:absolute; left:12px; right:12px; bottom:12px; display:flex; gap:8px;
          align-items:center; background:rgba(15,27,45,0.86); border:1px solid #1e3a5f;
          border-radius:12px; padding:8px 12px; backdrop-filter:blur(6px); }
  #ctrl button { background:#1d4ed8; color:#fff; border:none; border-radius:8px;
                 padding:6px 12px; font-weight:700; cursor:pointer; font-size:13px; }
  #ctrl button.cam { background:#0e1a2c; color:#93c5fd; border:1px solid #1e3a5f;
                     padding:5px 10px; font-size:11px; font-weight:600; }
  #ctrl button.cam.on { background:#1d4ed8; color:#fff; border-color:#1d4ed8; }
  #ctrl select { background:#0e1a2c; color:#e2e8f0; border:1px solid #1e3a5f;
                 border-radius:8px; padding:5px 6px; font-size:12px; }
  #scrub { flex:1; accent-color:#1d4ed8; height:4px; cursor:pointer; }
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
    <div class="ph"><span class="dot" style="background:#34d399"></span><b id="phL">--</b>
      <div class="bar"><i id="barL" style="background:#34d399"></i></div></div>
    <div class="ph"><span class="dot" style="background:#fb923c"></span><b id="phR">--</b>
      <div class="bar"><i id="barR" style="background:#fb923c"></i></div></div>
  </div>
  <div class="hudbox" id="hudTR">DIGITAL TWIN &middot; FSR REPLAY<span id="metaLine"></span></div>
  <div id="ctrl">
    <button id="bPlay">&#10074;&#10074;</button>
    <select id="selSpeed">
      <option value="0.25">0.25x</option><option value="0.5">0.5x</option>
      <option value="1" selected>1x</option><option value="2">2x</option>
      <option value="4">4x</option>
    </select>
    <input id="scrub" type="range" min="0" max="100" step="0.01" value="0"/>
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

const wrap = document.getElementById('wrap');
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.06;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0e0e0e);
scene.fog = new THREE.Fog(0x0e0e0e, 1600, 4200);

const camera = new THREE.PerspectiveCamera(42, 2, 5, 12000);
camera.position.set(420, 330, 620);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 90, 0);
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 150;
controls.maxDistance = 3500;

// Lights (rig follows the walker)
scene.add(new THREE.HemisphereLight(0x93b8ff, 0x0a1220, 0.9));
const rig = new THREE.Group();
scene.add(rig);
const sun = new THREE.DirectionalLight(0xdfeaff, 1.7);
sun.position.set(320, 820, 260);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
sun.shadow.camera.left = -700; sun.shadow.camera.right = 700;
sun.shadow.camera.top = 700; sun.shadow.camera.bottom = -700;
sun.shadow.camera.near = 100; sun.shadow.camera.far = 2400;
sun.shadow.bias = -0.0004;
rig.add(sun); rig.add(sun.target);
const accentLight = new THREE.PointLight(0x3b82f6, 0.6, 2600);
accentLight.position.set(-380, 260, -220);
rig.add(accentLight);

// Ground
const gplane = new THREE.Mesh(
  new THREE.PlaneGeometry(9000, 9000).rotateX(-Math.PI / 2),
  new THREE.MeshStandardMaterial({ color: 0x0c1522, roughness: 0.96 })
);
gplane.receiveShadow = true;
scene.add(gplane);
const grid = new THREE.GridHelper(9000, 90, 0x27548c, 0x152238);
grid.position.y = 0.4;
grid.material.transparent = true;
grid.material.opacity = 0.55;
scene.add(grid);

// ---------------- foot construction ----------------
function smoothstepf(a, b, x) {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
}

function buildFootGeometry(mirror) {
  // Outline in shape space (x lateral, y anterior), medial arch at -x (right foot).
  const raw = [
    [0, -140], [34, -131], [45, -102], [47, -62], [44, -24], [46, 22],
    [49, 62], [45, 97], [31, 126], [13, 139], [0, 141], [-15, 137],
    [-31, 124], [-40, 96], [-42, 64], [-35, 28], [-30, -8], [-34, -54],
    [-42, -96], [-35, -126]
  ];
  let pts = raw.map(p => new THREE.Vector2(mirror ? -p[0] : p[0], p[1]));
  if (mirror) pts = pts.reverse();
  const shape = new THREE.Shape();
  shape.moveTo(pts[0].x, pts[0].y);
  shape.splineThru(pts.slice(1));
  shape.closePath();
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 44, bevelEnabled: true, bevelThickness: 8, bevelSize: 7,
    bevelSegments: 3, curveSegments: 8, steps: 1
  });
  geo.translate(0, 0, 8); // sole exactly at z=0
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const hz = Math.min(Math.max(z / 60, 0), 1);
    x *= 1 - 0.34 * hz * hz;                       // taper toward the top
    y = -24 + (y + 24) * (1 - 0.22 * hz * hz);
    z *= 1 - 0.55 * smoothstepf(30, 135, y);       // toe wedge drops down
    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  geo.rotateX(-Math.PI / 2); // -> x lateral, y up, z = -anterior
  return geo;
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
  root.add(yawG); yawG.add(rollG); rollG.add(pivotG); pivotG.add(meshG);
  yawG.rotation.y = DATA.yaw[side] * D2R;

  const geo = buildFootGeometry(isL);
  const mat = new THREE.MeshStandardMaterial({
    color: 0x2e63c9, metalness: 0.18, roughness: 0.34, transparent: true,
    opacity: 0.5, side: THREE.DoubleSide, emissive: 0x0a1e3f,
    emissiveIntensity: 0.6, depthWrite: false
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  mesh.renderOrder = 2;
  meshG.add(mesh);
  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(geo, 26),
    new THREE.LineBasicMaterial({ color: 0x60a5fa, transparent: true, opacity: 0.3 })
  );
  edges.renderOrder = 3;
  meshG.add(edges);

  // Ankle stub + holo cuff (twin stops at the ankle)
  const ankle = new THREE.Mesh(
    new THREE.CylinderGeometry(23, 28, 92, 20), mat.clone()
  );
  ankle.position.set(0, 86, 52);
  ankle.rotation.x = -0.1;
  ankle.castShadow = true;
  ankle.renderOrder = 2;
  meshG.add(ankle);
  const cuff = new THREE.Mesh(
    new THREE.TorusGeometry(27, 3, 10, 26).rotateX(Math.PI / 2),
    new THREE.MeshBasicMaterial({ color: color, transparent: true, opacity: 0.85 })
  );
  cuff.position.set(0, 128, 48);
  cuff.renderOrder = 3;
  meshG.add(cuff);

  // Sensor discs on the sole
  const sensors = [];
  for (const [sx, sy] of DATA.sensors[side]) {
    const disc = new THREE.Mesh(
      new THREE.CircleGeometry(15, 22).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: 0x123a7a, transparent: true,
                                    opacity: 0.95, depthWrite: false })
    );
    disc.position.set(sx, 2.2, -sy);
    disc.renderOrder = 4;
    meshG.add(disc);
    sensors.push(disc);
  }

  // COP marker
  const cop = new THREE.Mesh(
    new THREE.SphereGeometry(8, 18, 14),
    new THREE.MeshBasicMaterial({ color: color })
  );
  cop.position.y = 5;
  cop.renderOrder = 5;
  meshG.add(cop);

  // GRF arrow lives in world space
  const arrow = new THREE.ArrowHelper(
    new THREE.Vector3(0, 1, 0), new THREE.Vector3(), 100, color, 24, 11
  );
  scene.add(arrow);

  scene.add(root);
  feet[side] = { root, rollG, pivotG, meshG, sensors, cop, arrow, d: DATA[side] };

  // COP ground trail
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

// ---------------- playback ----------------
let simT = 0, playing = true, speed = 1, loop = true;
let camMode = 'follow';
let followZ = 0;
let lastWall = performance.now();

const el = id => document.getElementById(id);
const bPlay = el('bPlay'), scrub = el('scrub'), tLbl = el('tLbl');
scrub.max = DUR;
el('metaLine').innerHTML =
  DATA.meta.steps + ' steps &middot; ' + DATA.meta.cadence_spm + ' spm &middot; ~' +
  DATA.meta.speed_mps + ' m/s<br/>stride assumed ' + DATA.meta.stride_m + ' m';

function lerpArr(arr, i0, i1, a) { return arr[i0] + (arr[i1] - arr[i0]) * a; }

function apply(T) {
  const fi = Math.min(Math.max(T * FPS, 0), N - 1);
  const i0 = Math.floor(fi);
  const i1 = Math.min(i0 + 1, N - 1);
  const a = fi - i0;

  let bodyZ = 0;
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
    for (let s = 0; s < 8; s++) {
      const f = lerpArr(d.f[s], i0, i1, a);
      const fn = Math.min(f / DATA.fmax, 1);
      const disc = F.sensors[s];
      disc.material.color.setHSL(0.62 * (1 - fn), 0.9, 0.16 + 0.5 * fn);
      disc.scale.setScalar(0.65 + 1.0 * Math.sqrt(fn));
    }

    const cxOK = d.cx[i0] != null && d.cx[i1] != null;
    if (stance && cxOK) {
      F.cop.visible = true;
      F.cop.position.set(lerpArr(d.cx, i0, i1, a), 4, -lerpArr(d.cy, i0, i1, a));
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
    phEl.textContent = stance ? 'STANCE' : 'SWING';
    phEl.style.color = stance ? '#e2e8f0' : '#64748b';
    barEl.style.width =
      (Math.min(lerpArr(DATA.grf[side], i0, i1, a) / DATA.grfmax, 1) * 100) + '%';
  }

  // camera follow + infinite floor illusion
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
  tLbl.textContent = T.toFixed(1) + ' / ' + DUR.toFixed(1) + ' s';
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
    """Return the self-contained HTML for the digital twin viewer."""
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
    height=680,
    stride_m=DEFAULT_STRIDE_M,
    show_header=True,
):
    """
    Render the full 'Digital Twin Replay' section (header, metrics, 3D viewer)
    for a gait dataframe whose first 17 positional columns are
    [time_s, L1..L8, R1..R8]. Safe to call from any tab.
    """
    import streamlit as st
    import streamlit.components.v1 as components

    try:
        states = reconstruct_walk(df, stride_m=stride_m)
    except TwinError as e:
        st.info(f"Digital twin unavailable for this recording: {e}")
        return None
    except Exception as e:  # never break the analysis pipeline
        st.warning(f"Digital twin reconstruction failed: {e}")
        return None

    if show_header:
        st.markdown(
            '<p class="section-header">Digital Twin Replay</p>',
            unsafe_allow_html=True,
        )

    m = states["meta"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Steps Replayed", m["steps"])
    c2.metric("Cadence", f"{m['cadence_spm']:.0f} spm")
    c3.metric("Est. Speed", f"{m['speed_mps']:.2f} m/s")
    c4.metric("Twin Duration", f"{m['duration_s']:.0f} s")

    components.html(build_twin_html(states, height_px=height), height=height + 8)

    for w in m["warnings"]:
        st.caption(f"Note: {w}.")
    st.caption(
        "Foot-to-ankle twin reconstructed from the 8-FSR arrays only: stance/swing, "
        "cadence, per-sensor loading, COP and GRF are measured; foot pitch/roll are "
        "inferred from the pressure distribution (heel/forefoot rocker model) and the "
        f"swing path is a plausible interpolation. Stride length is assumed at "
        f"{m['stride_m']:.2f} m since FSRs cannot measure step length."
    )
    return states
