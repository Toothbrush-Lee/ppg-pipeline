# SPDX-License-Identifier: MIT
"""Main PPG processing pipeline — dataclass-based signal representation.

Usage:
    from ppg_pipeline import PPGSignal, process_ppg

    sig = PPGSignal(raw, fs=100, name="device_335_seg0")
    result = process_ppg(sig)
    print(result.biomarkers.get_hrv())
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from ppg_pipeline.preprocessing import preprocess_ppg
from ppg_pipeline.beat_detection import detect_beats, BeatDetectorConfig
from ppg_pipeline.fiducials import extract_fiducials
from ppg_pipeline.biomarkers import extract_biomarkers
from ppg_pipeline.quality import get_ppg_sqi


# ---------------------------------------------------------------------------
# Dataclass signal representation
# ---------------------------------------------------------------------------

@dataclass
class PPGSignal:
    """Clean PPG signal container replacing pyPPG's DotMap + exec() pattern.

    Attributes:
        raw: Raw PPG signal values.
        fs: Sampling frequency in Hz.
        name: Optional record identifier.
        start: Start sample index (default 0).
    """
    raw: np.ndarray
    fs: float
    name: str = ""
    start: int = 0

    # Populated by preprocessing
    filt: np.ndarray | None = field(default=None, repr=False)
    d1: np.ndarray | None = field(default=None, repr=False)
    d2: np.ndarray | None = field(default=None, repr=False)
    d3: np.ndarray | None = field(default=None, repr=False)

    @property
    def end(self) -> int:
        return self.start + len(self.raw)

    def __len__(self) -> int:
        return len(self.raw)


@dataclass
class FiducialPoints:
    """PPG fiducial points for all detected heartbeats.

    Attributes:
        on: Pulse onset indices.
        sp: Systolic peak indices.
        dn: Dicrotic notch indices.
        dp: Diastolic peak indices.
        u, v, w: 1st derivative fiducial points.
        a, b, c, d, e, f: 2nd derivative fiducial points.
        p1, p2: 3rd derivative fiducial points.
    """
    on: np.ndarray      # pulse onsets
    sp: np.ndarray      # systolic peaks
    dn: np.ndarray      # dicrotic notches
    dp: np.ndarray      # diastolic peaks
    u: np.ndarray | None = None
    v: np.ndarray | None = None
    w: np.ndarray | None = None
    a: np.ndarray | None = None
    b: np.ndarray | None = None
    c: np.ndarray | None = None
    d: np.ndarray | None = None
    e: np.ndarray | None = None
    f: np.ndarray | None = None
    p1: np.ndarray | None = None
    p2: np.ndarray | None = None

    # SQI per beat
    sqi: np.ndarray | None = field(default=None, repr=False)

    # Sampling frequency (set by process_ppg for IBI convenience)
    fs: float | None = field(default=None, repr=False)

    def __post_init__(self):
        self.on = np.asarray(self.on, dtype=int)
        self.sp = np.asarray(self.sp, dtype=int)
        self.dn = np.asarray(self.dn, dtype=float)
        self.dp = np.asarray(self.dp, dtype=float)

    @property
    def n_beats(self) -> int:
        return len(self.sp)

    def get_ibi_ms(self) -> np.ndarray:
        """Inter-beat intervals in milliseconds."""
        if len(self.sp) < 2:
            return np.array([])
        if self.fs is not None:
            return np.diff(self.sp.astype(float)) / self.fs * 1000
        return np.diff(self.sp.astype(float))

    def get_hr_instant(self, fs: float) -> np.ndarray:
        """Instantaneous heart rate in BPM."""
        ibi = np.diff(self.sp.astype(float)) / fs * 1000
        return 60000.0 / ibi

    def get_hrv(self, fs: float) -> dict:
        """Compute HRV metrics from systolic peak intervals.

        Returns dict with: hr_mean_bpm, hr_std_bpm, sdnn_ms, rmssd_ms, pnn50_pct, n_beats.
        """
        if len(self.sp) < 3:
            return {}
        ibi = np.diff(self.sp.astype(float)) / fs * 1000
        hr = 60000.0 / ibi
        return {
            'n_beats': len(self.sp),
            'hr_mean_bpm': round(float(np.mean(hr)), 1),
            'hr_std_bpm': round(float(np.std(hr)), 1),
            'hr_min_bpm': round(float(np.min(hr)), 1),
            'hr_max_bpm': round(float(np.max(hr)), 1),
            'sdnn_ms': round(float(np.std(ibi)), 1),
            'rmssd_ms': round(float(np.sqrt(np.mean(np.square(np.diff(ibi))))), 1),
            'pnn50_pct': round(float(np.sum(np.abs(np.diff(ibi)) > 50) / len(ibi) * 100), 1),
        }

    def to_dict(self) -> dict[str, np.ndarray]:
        """Export all fiducial points as a dict."""
        result = {'on': self.on, 'sp': self.sp, 'dn': self.dn, 'dp': self.dp}
        for key in ('u', 'v', 'w', 'a', 'b', 'c', 'd', 'e', 'f', 'p1', 'p2'):
            val = getattr(self, key)
            if val is not None:
                result[key] = val
        return result


@dataclass
class Biomarkers:
    """PPG biomarker values and statistics.

    Attributes:
        definitions: Per-category biomarker definitions (name, description, unit).
        values: Per-category dict of {biomarker_name: array_of_per_beat_values}.
        statistics: Per-category dict of {biomarker_name: dict_of_stats}.
    """
    definitions: dict[str, list[tuple[str, str, str]]]
    values: dict[str, dict[str, np.ndarray]]
    statistics: dict[str, dict[str, dict[str, float]]]


@dataclass
class PPGResult:
    """Complete result of the PPG processing pipeline.

    Attributes:
        signal: Input signal with filt/d1/d2/d3 populated by preprocessing.
        fiducials: Detected waveform landmarks for all beats.
        biomarkers: Per-beat values and summary statistics for 102 biomarkers.
        sqi_mean: Mean Signal Quality Index (0-1) across all beats.
    """
    signal: PPGSignal
    fiducials: FiducialPoints
    biomarkers: Biomarkers
    sqi_mean: float


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def process_ppg(
    sig: PPGSignal,
    *,
    filtering: bool = True,
    config: BeatDetectorConfig | None = None,
    correct_fiducials: bool = True,
) -> PPGResult:
    """Run the full PPG processing pipeline.

    Args:
        sig: PPG signal container (raw data + sampling rate).
        filtering: Apply bandpass filtering during preprocessing.
        config: Beat detector configuration (uses defaults if None).
        correct_fiducials: Apply post-hoc fiducial point correction.

    Returns:
        PPGResult with fiducial points, biomarkers, and signal quality.

    Example:
        sig = PPGSignal(raw_data, fs=100, name="device_335")
        result = process_ppg(sig)
        print(result.fiducials.get_hrv(sig.fs))
    """
    # Step 1: Preprocessing
    filt, d1, d2, d3 = preprocess_ppg(sig.raw, sig.fs, filtering=filtering)
    sig.filt = filt
    sig.d1 = d1
    sig.d2 = d2
    sig.d3 = d3

    # Step 2: Beat detection (Aboy algorithm)
    peaks, onsets = detect_beats(filt, sig.fs, config=config)

    if len(peaks) < 3:
        # Not enough beats — return empty result
        fp = FiducialPoints(
            on=np.array(onsets, dtype=int),
            sp=np.array(peaks, dtype=int),
            dn=np.array([], dtype=int),
            dp=np.array([], dtype=int),
        )
        return PPGResult(
            signal=sig,
            fiducials=fp,
            biomarkers=Biomarkers({}, {}, {}),
            sqi_mean=0.0,
        )

    # Step 3: Full fiducial point extraction
    fp_dict = extract_fiducials(filt, d1, d2, d3, sig.fs, peaks, onsets, correct=correct_fiducials)

    # Step 4: Biomarker extraction (74 features per beat)
    bm_defs, bm_vals, bm_stats = extract_biomarkers(
        filt, d1, d2, d3, sig.fs, peaks,
        np.array(onsets, dtype=int), fp_dict,
    )

    # Step 5: Signal Quality Index
    sqi_arr = get_ppg_sqi(filt, int(sig.fs), peaks.astype(int))
    sqi_mean = float(np.nanmean(sqi_arr)) if len(sqi_arr) > 0 else 0.0

    # Assemble result
    fp = FiducialPoints(
        on=np.array(onsets, dtype=int),
        sp=np.array(peaks, dtype=int),
        dn=fp_dict.get('dn', np.array([])),
        dp=fp_dict.get('dp', np.array([])),
        u=fp_dict.get('u'), v=fp_dict.get('v'), w=fp_dict.get('w'),
        a=fp_dict.get('a'), b=fp_dict.get('b'), c=fp_dict.get('c'),
        d=fp_dict.get('d'), e=fp_dict.get('e'), f=fp_dict.get('f'),
        p1=fp_dict.get('p1'), p2=fp_dict.get('p2'),
        sqi=sqi_arr,
    )
    fp.fs = sig.fs

    return PPGResult(
        signal=sig,
        fiducials=fp,
        biomarkers=Biomarkers(definitions=bm_defs, values=bm_vals, statistics=bm_stats),
        sqi_mean=sqi_mean,
    )
