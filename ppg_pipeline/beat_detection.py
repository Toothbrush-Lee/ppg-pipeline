# SPDX-License-Identifier: MIT
"""PPG beat detection using the improved Aboy et al. (2005) algorithm.

Reference: Aboy M et al., "An automatic beat detection algorithm for pressure
signals." IEEE Trans Biomed Eng 2005; 52: 1662-70.

Original Matlab: Peter H. Charlton (King's College London / Cambridge)
Python port: Marton A. Goda (Technion, 2022)
Refactored: Clean NumPy 2.0+ compatible, no DotMap, no exec().
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.signal import (
    filtfilt, find_peaks, periodogram,
    kaiserord, firwin, detrend, lfilter, resample,
    butter,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RESAMPLE_FS = 75.0           # resampling target frequency (Hz)
WINDOW_SEC = 10              # sliding window duration (seconds)
WINDOW_OVERLAP = 0.8         # overlap fraction between windows
DETECTOR_TR_PCT = 50         # default percentile threshold for maxima detection
INTENSITY_PROMINENCE = 0.25  # prominence multiplier for PPGdet intensity mode


# ---------------------------------------------------------------------------
# Beat detector configuration
# ---------------------------------------------------------------------------

@dataclass
class BeatDetectorConfig:
    """Configuration for the Aboy beat detector."""
    fl: float = 30.0        # lower HR bound (bpm)
    fh: float = 200.0       # upper HR bound (bpm)
    deriv_threshold: float = 75.0
    upper_hr_thresh_prop: float = 2.25
    lower_hr_thresh_prop: float = 0.5
    win_size: float = 10.0  # seconds
    peak_detector: str = "PPGdet"  # "ABD" or "PPGdet"

    @property
    def fl_hz(self) -> float:
        return self.fl / 60.0

    @property
    def fh_hz(self) -> float:
        return self.fh / 60.0


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def detect_beats(
    sig: np.ndarray,
    fs: float,
    config: BeatDetectorConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect systolic peaks and pulse onsets in a PPG signal.

    Args:
        sig: Filtered PPG signal (1-d array).
        fs: Sampling frequency in Hz.
        config: Detector parameters (uses defaults if None).

    Returns:
        (peaks, onsets): Indices of systolic peaks and pulse onsets.
    """
    if config is None:
        config = BeatDetectorConfig()

    x = resample(sig, int(len(sig) * (RESAMPLE_FS / fs)))
    fs_resamp = RESAMPLE_FS
    win_sec = WINDOW_SEC
    w = int(fs_resamp * win_sec)

    # Sliding windows
    win_starts = np.arange(0, len(x), round(WINDOW_OVERLAP * w), dtype=int)
    win_starts = win_starts[: max(np.where(win_starts >= len(x) - w)[0][0], 0) + 1] if len(win_starts) > 0 else win_starts
    if len(win_starts) == 0:
        win_starts = np.array([0])
    win_starts = np.append(win_starts, len(x) + 1 - w)

    # Initial maxima detection
    hr_win = 0
    px = _detect_maxima(x, 0, hr_win, config.peak_detector)
    if len(px) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    all_p4 = np.array([], dtype=int)
    all_hr = np.full(len(win_starts) - 1, np.nan)
    hr_past = 0
    hrvi = 0.0

    for win_no in range(len(win_starts) - 1):
        curr_els = slice(win_starts[win_no], win_starts[win_no] + w)
        curr_x = x[curr_els]

        # Filter no.1 — weak bandpass
        y1 = _def_bandpass(curr_x, fs_resamp, 0.9 * config.fl_hz, 3 * config.fh_hz)
        hr = _estimate_hr(y1, fs_resamp, config, hr_past)
        hr_past = hr
        all_hr[win_no] = hr

        if config.peak_detector == "PPGdet" and hr > 40:
            if win_no == 0:
                p1 = _detect_maxima(y1, 0, hr_win, config.peak_detector)
                tr = np.percentile(np.diff(p1), 50)
                pks_diff = np.diff(p1)
                pks_diff = pks_diff[pks_diff >= tr]
                hrvi = np.std(pks_diff) / np.mean(pks_diff) * 5

            hr_win = fs_resamp / ((1 + hrvi) * 3)
        else:
            hr_win = 0

        # Filter no.2 — derivative filter
        y2 = _def_bandpass(curr_x, fs_resamp, 0.9 * config.fl_hz, 2.5 * hr / 60.0)
        y2_deriv = _estimate_deriv(y2)
        p2 = _detect_maxima(y2_deriv, config.deriv_threshold, hr_win, config.peak_detector)

        # Filter no.3 — moderate bandpass
        y3 = _def_bandpass(curr_x, fs_resamp, 0.9 * config.fl_hz, 10 * hr / 60.0)
        p3 = _detect_maxima(y3, DETECTOR_TR_PCT, hr_win, config.peak_detector)

        p4 = _find_pulse_peaks(p2, p3)
        p4 = np.unique(p4)

        if config.peak_detector == "PPGdet" and len(p4) > round(win_sec / 2):
            pks_diff = np.diff(p4)
            tr = np.percentile(pks_diff, 30)
            pks_diff = pks_diff[pks_diff >= tr]
            med_hr = np.nanmedian(all_hr[all_hr > 0])
            if med_hr > 0 and np.mean(pks_diff) > med_hr * 0.5 and np.mean(pks_diff) < med_hr * 1.5:
                hrvi = np.std(pks_diff) / np.mean(pks_diff) * 10

        all_p4 = np.concatenate([all_p4, win_starts[win_no] + p4])

    all_p4 = np.unique(all_p4.astype(int))

    # Correct IBI
    median_hr = float(np.nanmedian(all_hr))
    if np.isnan(median_hr) or median_hr <= 0:
        median_hr = 60.0
    peaks, _ = _correct_ibi(all_p4, px, median_hr, fs_resamp, config)

    # Map peaks back to original sampling rate
    peaks_orig = (all_p4 / fs_resamp * fs).astype(int)
    onsets, peaks = _find_onsets(sig, fs, config, peaks_orig, 60.0 / median_hr * fs_resamp)

    # Correct peaks — ensure each peak is the max between consecutive onsets
    for i in range(len(peaks) - 1):
        max_loc = int(np.argmax(sig[onsets[i]:onsets[i + 1]]) + onsets[i])
        if peaks[i] != max_loc:
            peaks[i] = max_loc

    # Re-compute onsets
    onsets, peaks = _find_onsets(sig, fs, config, peaks, 60.0 / median_hr * fs_resamp)

    # Remove duplicates and invalid pairs
    dups = np.where(np.diff(onsets) == 0)[0]
    if len(dups) > 0:
        peaks = np.delete(peaks, dups)
        onsets = np.delete(onsets, dups)

    too_close = np.where((peaks - onsets) < fs / 30)[0]
    if len(too_close) > 0:
        peaks = np.delete(peaks, too_close)
        onsets = np.delete(onsets, too_close)

    return peaks.astype(int), np.array(onsets, dtype=int)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _detect_maxima_above_percentile(
    sig: np.ndarray, percentile: float,
) -> np.ndarray:
    """Find local maxima above a percentile threshold."""
    tr = np.percentile(sig, percentile)
    s1, s2, s3 = sig[2:], sig[1:-1], sig[:-2]
    m = 1 + np.where((s1 < s2) & (s3 < s2))[0]
    return m[sig[m] > tr]


def _detect_maxima(
    sig: np.ndarray,
    percentile: float,
    hr_win: float,
    peak_detector: str,
) -> np.ndarray:
    """Detect all maxima in a signal above a given percentile threshold."""
    if peak_detector == "ABD" or hr_win == 0:
        return _detect_maxima_above_percentile(sig, percentile)

    # PPGdet mode with hr_win > 0: intensity-based detection
    max_loc = find_peaks(sig, distance=hr_win)[0]
    min_loc = find_peaks(-sig, distance=hr_win)[0]

    intensity = []
    for m in max_loc:
        values = np.abs(m - min_loc)
        min_v = np.min(values)
        min_i = np.where(min_v == values)[0][0]
        intensity.append(sig[m] - sig[min_loc[min_i]])

    tr2 = np.mean(intensity) * INTENSITY_PROMINENCE
    return find_peaks(sig + np.min(sig), prominence=tr2, distance=hr_win)[0]


def _def_bandpass(
    sig: np.ndarray,
    fs: float,
    lower_cutoff: float,
    upper_cutoff: float,
) -> np.ndarray:
    """Bandpass filter using 4th-order Butterworth."""
    nyquist = fs / 2.0
    lo = max(lower_cutoff / nyquist, 0.01)
    hi = min(upper_cutoff / nyquist, 0.99)
    if lo >= hi:
        return sig
    b, a = butter(4, [lo, hi], btype='band')
    return filtfilt(b, a, sig)


def _elim_vlfs(
    sig: np.ndarray,
    fs: float,
    lower_cutoff: float,
    Dstop: float = 0.01,
    Dpass: float = 0.05,
) -> np.ndarray:
    """Remove very low frequencies using Kaiser window FIR filter."""
    Fpass = 1.3 * lower_cutoff
    Fstop = 0.8 * lower_cutoff

    sig = np.asarray(sig, dtype=float)
    sig[np.isnan(sig)] = np.nanmean(sig)

    ripple = -20 * np.log10(Dstop)
    width = abs(Fpass - Fstop) / (fs / 2)
    N, beta = kaiserord(ripple, width)
    if N * 3 > len(sig):
        N = round(N / 3)
    b = firwin(N, lower_cutoff * 2 / fs, window=('kaiser', beta), scale=True)
    filt = filtfilt(b, 1, sig)
    return sig - filt


def _elim_vhfs(
    sig: np.ndarray,
    fs: float,
    upper_cutoff: float,
    Dstop: float = 0.03,
    Dpass: float = 0.05,
) -> np.ndarray:
    """Remove very high frequencies using Kaiser window FIR filter."""
    Fpass = 1.2 * upper_cutoff
    Fstop = 0.8 * upper_cutoff

    sig = np.asarray(sig, dtype=float)
    sig[np.isnan(sig)] = np.nanmean(sig)

    if Fpass / (fs / 2) >= 1:
        return sig

    ripple = -20 * np.log10(Dstop)
    width = abs(Fpass - Fstop) / (fs / 2)
    N, beta = kaiserord(ripple, width)
    if N * 3 > len(sig):
        N = round(N / 3)
    b = firwin(N, upper_cutoff * 2 / fs, window=('kaiser', beta), scale=True)
    s_dt = detrend(sig)
    return filtfilt(b, 1, s_dt)


def _estimate_hr(
    sig: np.ndarray,
    fs: float,
    config: BeatDetectorConfig,
    hr_past: float,
) -> int:
    """Estimate heart rate from PSD of a signal window."""
    blackman_win = np.blackman(len(sig))
    f, pxx = periodogram(sig, fs, blackman_win)

    if (hr_past / 60.0 < config.fl_hz) or (hr_past / 60.0 > config.fh_hz):
        rel_els = np.where((f >= config.fl_hz) & (f <= config.fh_hz))[0]
    else:
        rel_els = np.where((f >= hr_past / 60.0 * 0.5) & (f <= hr_past / 60.0 * 1.4))[0]

    if len(rel_els) == 0:
        return int(hr_past) if hr_past > 0 else 60

    rel_p = pxx[rel_els]
    rel_f = f[rel_els]
    max_el = np.argmax(rel_p)
    hr = int(rel_f[max_el] * 60)
    return hr


def _estimate_deriv(sig: np.ndarray) -> np.ndarray:
    """Compute 1st derivative via Savitzky-Golay (win_size=5)."""
    return _savitzky_golay(sig, deriv_no=1, win_size=5)


def _savitzky_golay(sig: np.ndarray, deriv_no: int, win_size: int) -> np.ndarray:
    """Savitzky-Golay filter for a given derivative order and window size.

    Coefficients from A. Gorry, Analytical Chemistry 62 (1990): 570-573.
    """
    # Coefficient tables
    _coeffs = {
        (0, 5): ([-3, 12, 17, 12, -3], 35),
        (0, 7): ([-2, 3, 6, 7, 6, 3, -2], 21),
        (0, 9): ([-21, 14, 39, 54, 59, 54, 39, 14, -21], 231),
        (1, 5): ([-2, -1, 0, 1, 2], 10),
        (1, 7): ([-3, -2, -1, 0, 1, 2, 3], 28),
        (1, 9): ([-4, -3, -2, -1, 0, 1, 2, 3, 4], 60),
        (2, 5): ([2, -1, -2, -1, 2], 7),
        (2, 7): ([5, 0, -3, -4, -3, 0, 5], 42),
        (2, 9): ([28, 7, -8, -17, -20, -17, -8, 7, 28], 462),
        (3, 5): ([-1, 2, 0, -2, 1], 2),
        (3, 7): ([-1, 1, 1, 0, -1, -1, 1], 6),
        (3, 9): ([-14, 7, 13, 9, 0, -9, -13, -7, 14], 198),
        (4, 7): ([3, -7, 1, 6, 1, -7, 3], 11),
        (4, 9): ([14, -21, -11, 9, 18, 9, -11, -21, 14], 143),
    }

    coeffs, norm_factor = _coeffs[(deriv_no, win_size)]

    if deriv_no % 2 == 1:
        coeffs = [-c for c in coeffs]

    filtered = lfilter(coeffs, [1, 0], sig)
    half_win = int(np.floor(win_size * 0.5))
    s_len = len(sig)
    zero_pad = np.full(half_win, filtered[win_size])
    sig_in = filtered[win_size - 1:s_len]
    sig_end = np.full(half_win, filtered[s_len - 1])
    deriv = np.concatenate([zero_pad, sig_in, sig_end]) / norm_factor
    return deriv


def _find_pulse_peaks(p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Match derivative peaks to potential pulse locations."""
    p4 = np.full(len(p2), np.nan)
    for k in range(len(p2)):
        candidates = np.where(p3 > p2[k])[0]
        if len(candidates) > 0:
            p4[k] = p3[candidates[0]]
    p4 = p4[~np.isnan(p4)].astype(int)
    return p4


def _correct_ibi(
    p: np.ndarray,
    m: np.ndarray,
    hr: float,
    fs: float,
    config: BeatDetectorConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Correct inter-beat interval errors.

    Returns:
        (peaks_corrected, fn_mask): Corrected peaks and false-negative mask.
    """
    if len(p) == 0 or len(m) == 0:
        return np.array([], dtype=float), np.array([], dtype=bool)

    # Correct location errors by snapping to nearest maxima
    pc1_vals = []
    for pk in p:
        idx = np.argmin(np.abs(m - pk))
        pc1_vals.append(m[idx])
    pc1 = np.array(pc1_vals)

    if len(pc1) < 2:
        return pc1, np.array([], dtype=bool)

    # Remove false positives (beats with IBI below threshold)
    d = np.diff(pc1) / fs
    hr_safe = hr if not np.isnan(hr) and hr > 0 else 60.0
    IBI_thresh = config.lower_hr_thresh_prop * 60.0 / hr_safe
    # Keep beats where the preceding IBI is >= threshold
    keep = np.where(d >= IBI_thresh)[0]
    if len(keep) == 0:
        return pc1, np.array([], dtype=bool)
    # Always include the last beat (the one after the last IBI)
    keep = np.append(keep, len(pc1) - 1)
    pc = pc1[keep.astype(int)]

    # Detect false negatives (beats with IBI above high threshold)
    if len(pc) >= 2:
        d2 = np.diff(pc) / fs
        IBI_thresh_high = config.upper_hr_thresh_prop * 60.0 / hr_safe
        fn = d2 > IBI_thresh_high
    else:
        fn = np.array([], dtype=bool)

    return pc, fn


def _find_onsets(
    sig: np.ndarray,
    fs: float,
    config: BeatDetectorConfig,
    peaks: np.ndarray,
    med_hr: float,
) -> tuple[list[int], np.ndarray]:
    """Find pulse onsets corresponding to systolic peaks."""
    # Re-filter for onset detection
    y1 = _def_bandpass(sig, fs, 0.9 * config.fl_hz, 3 * config.fh_hz)
    temp_oi0 = find_peaks(-y1, distance=med_hr * 0.3)[0]

    if len(peaks) == 0:
        return [], np.array([], dtype=int)

    # First onset
    candidates = temp_oi0[temp_oi0 < peaks[0]]
    if len(candidates) > 0:
        onsets = [candidates[-1]]
    else:
        onsets = [peaks[0] - round(fs / 50)]

    i = 1
    while i < len(peaks):
        min_SUT = fs * 0.12   # minimum Systolic Upslope Time: 120 ms
        min_DT = fs * 0.3     # minimum Diastolic Time: 300 ms

        mask = (
            (temp_oi0 < peaks[i]) &
            (temp_oi0 > onsets[i - 1]) &
            (peaks[i] - temp_oi0 > min_SUT) &
            (temp_oi0 - peaks[i - 1] > min_DT)
        )
        candidates = temp_oi0[mask]
        if len(candidates) > 0:
            onsets.append(candidates[-1])
            i += 1
        else:
            peaks = np.delete(peaks, i)

    return onsets, peaks
