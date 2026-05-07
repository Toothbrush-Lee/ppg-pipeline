# ppg-pipeline

Open-source PPG signal processing pipeline in Python. Beat detection via the
Aboy et al. (2005) algorithm, extraction of 15 fiducial point types, and
computation of 102 morphological biomarkers — all with a clean, typed API.

## Features

- **Beat detection** — robust systolic peak and onset detection using the Aboy
  et al. (2005) algorithm with configurable parameters
- **Fiducial points** — 15 waveform landmarks: systolic peak, onset, dicrotic
  notch, diastolic peak, plus 1st/2nd/3rd derivative points (u, v, w, a, b, c,
  d, e, f, p1, p2)
- **102 biomarkers** — timing, amplitude, ratio, and derivative-ratio features
  with per-beat statistics (mean, median, std, IQR, skewness, kurtosis, MAD)
- **Signal Quality Index** — per-beat SQI via template correlation
- **HRV metrics** — SDNN, RMSSD, PNN50, instantaneous HR, IBI series

## Installation

```bash
pip install ppg-pipeline
```

For development:

```bash
git clone https://github.com/Toothbrush-Lee/ppg-pipeline
cd ppg-pipeline
pip install -e ".[dev]"
```

## Quick Start

```python
import numpy as np
from ppg_pipeline import PPGSignal, process_ppg, BeatDetectorConfig

# Load your PPG signal (1-D numpy array sampled at 100 Hz)
ppg_raw: np.ndarray = ...
fs = 100.0

# Create a signal object
sig = PPGSignal(raw=ppg_raw, fs=fs, name="example")

# Run the full pipeline
result = process_ppg(sig, filtering=True)

# Inspect results
print(f"Beats detected: {result.fiducials.n_beats}")
print(f"Mean HR:       {result.fiducials.get_hr_instant(fs).mean():.0f} BPM")
print(f"Mean SQI:      {result.sqi_mean:.3f}")
print(f"SDNN:          {result.fiducials.get_hrv(fs)['sdnn']:.1f} ms")
print(f"RMSSD:         {result.fiducials.get_hrv(fs)['rmssd']:.1f} ms")

# Access biomarker statistics (102 features x 9 stats)
stats = result.biomarkers.statistics
print(f"Categories: {list(stats.keys())}")
```

## API Reference

### `PPGSignal`

Container for a PPG signal and its derived representations.

```python
sig = PPGSignal(raw=np.ndarray, fs=float, name="", start=0)
```

**Attributes:** `raw`, `fs`, `name`, `start`, `filt` (populated after preprocessing), `d1`, `d2`, `d3` (derivatives).

### `process_ppg(sig, *, filtering=True, config=None, correct_fiducials=True) -> PPGResult`

Run the complete pipeline: preprocessing → beat detection → fiducial extraction
→ biomarker computation → SQI assessment.

**Parameters:**
- `sig` — `PPGSignal` with raw data
- `filtering` — bandpass filter (0.5–12 Hz) and derivative computation
- `config` — optional `BeatDetectorConfig` for custom beat detection parameters
- `correct_fiducials` — refine fiducial point positions

**Returns:** `PPGResult` with `.fiducials`, `.biomarkers`, `.sqi_mean`.

### `PPGResult`

Dataclass returned by `process_ppg`:

| Attribute | Type | Description |
|-----------|------|-------------|
| `signal` | `PPGSignal` | Input signal (with filt/d1/d2/d3 populated) |
| `fiducials` | `FiducialPoints` | Detected waveform landmarks |
| `biomarkers` | `Biomarkers` | Computed biomarkers (values + statistics) |
| `sqi_mean` | `float` | Mean Signal Quality Index across beats |

### `FiducialPoints`

Fifteen waveform landmarks as `np.ndarray` of sample indices:

| Points | Description |
|--------|-------------|
| `on` | Beat onset |
| `sp` | Systolic peak |
| `dn` | Dicrotic notch |
| `dp` | Diastolic peak |
| `u` | 1st derivative maximum (rapid upstroke) |
| `v` | 1st derivative minimum (late systolic trough) |
| `w` | 1st derivative 2nd peak (early diastolic) |
| `a` | a-wave, 2nd derivative (early systolic acceleration peak) |
| `b` | b-wave, 2nd derivative (mid-systolic acceleration trough) |
| `c` | c-wave, 2nd derivative (late systolic acceleration peak) |
| `d` | d-wave, 2nd derivative (early diastolic acceleration trough) |
| `e` | e-wave, 2nd derivative (diastolic acceleration peak) |
| `f` | f-wave, 2nd derivative (late diastolic acceleration trough) |
| `p1` | p1, 3rd derivative |
| `p2` | p2, 3rd derivative |

**Methods:**

- `get_ibi_ms() -> np.ndarray` — inter-beat intervals in milliseconds
- `get_hr_instant(fs: float) -> np.ndarray` — instantaneous HR (BPM) per beat
- `get_hrv(fs: float) -> dict` — HRV metrics: `{'sdnn', 'rmssd', 'pnn50'}`
- `to_dict() -> dict[str, np.ndarray]` — all points as a flat dictionary
- `n_beats` (property) — number of detected beats

### `Biomarkers`

Contains definitions, per-beat values, and aggregated statistics for all biomarkers.

| Attribute | Type | Description |
|-----------|------|-------------|
| `definitions` | `dict[str, list]` | Biomarker definitions grouped by category |
| `values` | `dict` | Per-beat biomarker arrays |
| `statistics` | `dict` | Per-category stats (mean, median, std, p25, p75, iqr, skew, kurtosis, mad) |

Four biomarker categories:

| Category | Count | Examples |
|----------|-------|----------|
| Signal timing/amplitude | 35 | Tpi, Tsp, Asp, Adp, AUCsys, AUCdia |
| Signal ratios | 23 | IPA, AI, Asp/Aoff, RIp1, RIp2 |
| Derivative landmarks | 15 | Tu, Tv, Tw, Ta, Tb, Tc, Td, Te, Tf, Au, Av, Aw, Aa, Ab, Ac |
| Derivative ratios | 28 | Au/Av, Aw/Au, SC, AGIinf, (Ad-Ab)/Aa |

### `BeatDetectorConfig`

Configuration dataclass for the beat detection algorithm.

```python
BeatDetectorConfig(
    fl=0.5,                   # low cutoff frequency (Hz)
    fh=12.0,                  # high cutoff frequency (Hz)
    deriv_threshold=0.0,      # derivative threshold override (0 = auto)
    upper_hr_thresh_prop=2.5, # upper HR cutoff multiplier
    lower_hr_thresh_prop=0.5, # lower HR cutoff multiplier
    win_size=10,              # analysis window size (seconds)
    peak_detector="ABD",      # "ABD" or "PPGdet"
)
```

### `preprocess_ppg(sig, fs, *, filtering=True, f_low=0.5, f_high=12.0, order=4)`

Standalone bandpass filter + derivative computation. Returns `(filt, d1, d2, d3)`.

### `get_ppg_sqi(ppg, fs, annotations) -> np.ndarray`

Compute per-beat Signal Quality Index via template correlation. Returns array of
SQI values in [0, 1] where higher is better quality.

## Reference

Aboy, M., McNames, J., Thong, T., Tsunami, D., Ellenby, M. S., & Goldstein, B.
(2005). An automatic beat detection algorithm for pressure signals. *IEEE
Transactions on Biomedical Engineering, 52*(10), 1662–1670.

## License

MIT — see [LICENSE](LICENSE) for details.
