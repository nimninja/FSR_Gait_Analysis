# GaitSense FSR Gait Analysis

GaitSense is a smart insole gait analysis platform for Parkinson's Disease (PD) screening and monitoring.  
The system streams force data from **two 8-sensor FSR insoles** (16 channels total), computes COP-based gait features, runs a **2-stage ML inference pipeline** (PD vs Control, then severity), and stores patient sessions in MongoDB.

This repository includes:
- Streamlit clinical dashboard and data collection app
- Live Bluetooth/serial collection for both insoles
- High-power and low-power acquisition workflows
- COP/gait-cycle analytics and visualization
- 3D digital twin replay of each walk (foot-to-ankle, FSR-driven)
- Patient session history, trends, and PDF daily reports

---

## Main Application Entry Point

The primary app for this project is:

- `newstmainwithlp.py` (recommended)

It includes:
- Dashboard with patient-level daily/session review
- File-based inference
- Live continuous collection
- Patient tracking trends
- Low-power collection mode integration (with ESP32 protocol support)

---

## System Overview

### Hardware Flow
- Two ESP32-based insoles, each with 8 FSR channels
- Bluetooth serial stream from each insole
- Optional haptic/laser feedback commands (`L1/L0`, `R1/R0`) sent from app to insoles

### Software Flow
1. Read left/right sensor data over serial at ~100 Hz
2. Convert ADC -> resistance -> force (N)
3. Merge and align both feet into a 16-channel gait table
4. Compute COP trajectory and temporal gait features
5. Run ML inference:
   - Stage 1: PD vs Control
   - Stage 2 (if PD): severity class
6. Store session + patient metadata in MongoDB
7. Visualize trends and export daily PDF summaries

---

## Repository Highlights

- `newstmainwithlp.py` - Main Streamlit app with low-power mode support
- `digital_twin.py` - FSR-driven foot/ankle digital twin (reconstruction + 3D viewer)
- `newstmain.py` - Similar Streamlit app without LP-specific handling
- `esp32_code.c` - ESP32 firmware logic for continuous + low-power state machine
- `copscratch.py` - COP and feature extraction utilities
- `MONGODBGET.py` - MongoDB connection helper
- `serialfsr8.py` / `serialfstboth.py` - Serial logging tools
- `exp/` - Experimental ML training scripts

---

## Requirements

### Python
- Python 3.10+ (3.11 recommended)

### Python packages
Install the core dependencies:

```bash
pip install streamlit pandas numpy scipy plotly pyserial pymongo joblib reportlab matplotlib
```

If you use Conda, create an environment first, then install the same packages.

### Runtime assets required for inference
`newstmainwithlp.py` expects these model artifacts (searched in project root and `exp/`):

- `ETFINJbinary_pdsdf_model.pkl`
- `ETFINseveritysdf_pd_model.pkl`
- `ETFINscaler_bisdfnary.pkl`
- `ETFINscaler_sdfseverity.pkl`
- `ETFINclass_sdfnames.pkl`

If missing, inference will fail with a model file not found error.

---

## Setup

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install dependencies.
4. Ensure two insoles are paired and available as serial/Bluetooth ports.
5. Configure MongoDB connection (`MONGODBGET.py`).
6. Place required `.pkl` model files in either:
   - project root, or
   - `exp/`

---

## Running the App

From the repository root:

```bash
streamlit run newstmainwithlp.py
```

Open the local URL shown by Streamlit (usually `http://localhost:8501`).

---

## App Tabs (newstmainwithlp.py)

### 1) Dashboard
- Enter patient name to view history.
- See walk calendar, total sessions, and per-day aggregation.
- Compare session metrics and trends.
- Export daily report PDF.

### 2) File Analysis
- Upload gait `.txt` file.
- Compute COP and inference outputs.
- View:
  - COP trajectories (per foot)
  - COP velocity
  - Average force vs gait cycle
  - Digital Twin Replay (3D foot-to-ankle recreation of the walk)

### 3) Live Continuous Collection
- Connect left and right serial ports.
- Collect continuous 100 Hz stream from both insoles.
- Run inference and save session.
- Download outputs:
  - merged COP dataset
  - left/right per-foot CSV streams

### 4) Patient Tracking
- Pulls stored sessions from MongoDB.
- Visualizes PD probability and selected gait features over time.

### 5) Power Modes
- Supports low-power protocol (`LPSTART`/`HPSTART`) with ESP32 firmware.
- LP workflow:
  - monitor at 1 Hz
  - on walk detection, capture 50 s at 100 Hz in-device
  - burst transmit buffered data
- Same analytics/inference pipeline after collection.

---

## Data Format Notes

### Merged gait dataframe (internal pipeline)
Rows are:
- `time_s`
- `L1..L8` (left forces)
- `R1..R8` (right forces)
- `sum_left`
- `sum_right`

Derived COP columns are added during analysis for:
- left COP x/y
- right COP x/y
- combined COP x/y
- COP velocity

### Per-foot CSV download
Contains:
- `timestamp_unix`
- `s0..s7` (per-foot sensor forces)

---

## ESP32 Protocol (Low-Power Mode)

From `esp32_code.c`:
- Mode switch commands:
  - `LPSTART` -> enter low-power monitor
  - `HPSTART` -> return to continuous stream
- Status messages include `STATUS:*` lines.
- LP transmit payload format:
  - `seq,adc0,adc1,...,adc7`
  - terminal sentinel: `---END---`

The Streamlit app parses both continuous (`8 values`) and LP burst (`seq + 8 values`) formats.

---

## Digital Twin Replay

Every analyzed walk (uploaded file, live collection, or low-power capture) renders a
3D digital twin of both feet up to the ankle (`digital_twin.py`), replayed over the
full walk duration with play/pause, scrubbing, playback speed, step jump buttons,
gait-event ticks on the scrub bar, camera presets, and a live asymmetry panel.

Viewer polish (all driven by measured FSR data):
- Continuous sole pressure heatmap (IDW interpolation across the 8 sensors)
- Heel-strike / toe-off ticks + step counter / prev-next step
- Live L/R stance & swing times, bilateral asymmetry %, and step-time CV
  (Hausdorff / PhysioNet gaitpdb variability metric)
- COP butterfly diagram on the ground plane
- Shoe-size (US men) control that scales the foot mesh and sensor layout
- Clinical twin snapshot (PNG) downloadable and embedded in the daily PDF report
  when the session is saved

What is measured vs. inferred (FSR-only sensing):

- **Measured**: stance/swing timing, cadence, per-sensor loading (heatmap),
  per-foot COP with ground trail, relative vertical GRF, asymmetry, step-time CV.
- **Inferred from pressure distribution**: sagittal foot pitch via the heel-rocker /
  foot-flat / forefoot-rocker model, and inversion/eversion from the
  medial-lateral load imbalance.
- **Assumed**: swing-phase trajectory (minimum-jerk interpolation) and stride length
  (default 1.20 m, overridable in the UI). Assumed quantities are labeled in the UI.

The PhysioNet [Gait in Parkinson's Disease](https://physionet.org/content/gaitpdb/1.0.0/)
dataset (Hausdorff; 8 sensors/foot @ 100 Hz, ~2 min walks) uses the same modality and
is a good offline source for twin validation.

The viewer is a self-contained Three.js component (CDN) and plays back the entire walk
client-side at 50 Hz.

---

## MongoDB Notes

Patient sessions are stored in:
- database: `Patient-Data`
- collection: `patients`

`MONGODBGET.py` currently contains a hardcoded connection string.  
For production/safe sharing, move credentials to environment variables (for example, `.env`) and do not commit secrets.

---

## Troubleshooting

- **No serial ports listed**
  - Pair insoles first via OS Bluetooth settings.
  - Refresh ports in the app.
  - Manually enter port path (e.g., `COM3`, `COM4` on Windows).

- **Cannot open serial ports**
  - Ensure no other app is using the same ports.
  - Use different ports for left and right insoles.

- **No inference output**
  - Verify all required `.pkl` files exist.
  - Check uploaded/live data has valid force values.

- **MongoDB connection errors**
  - Validate URI and network access.
  - Confirm Atlas IP allowlist and credentials.

---

## Development Notes

- Main target for feature work: `newstmainwithlp.py`
- Data collection constants (baud, sample rate, thresholds, sensor order) are defined near the top of that file.
- Existing repo also includes experimental scripts under `exp/` for model training and feature experiments.

---

## Disclaimer

This project is intended for research/prototyping and should not be used as a standalone clinical diagnostic system without proper medical validation and regulatory review.
