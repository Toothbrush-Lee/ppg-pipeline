# SPDX-License-Identifier: MIT
"""PPG Signal Quality Index based on beat template correlation.

Port of pyPPG.ppg_sqi with NumPy 2.0 compatibility (np.nan instead of np.NaN).
"""

import numpy as np
from scipy.signal import detrend, find_peaks, correlate

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BEAT_INTERVAL_MULTIPLIER = 3  # max beat duration as fraction of sampling rate
HR_MIN_BPM = 20               # minimum valid heart rate
HR_MAX_BPM = 300              # maximum valid heart rate
NORMAL_BEAT_PCT = 0.5         # minimum fraction of beats in valid HR range


def get_ppg_sqi(ppg: np.ndarray, fs: int, annotations: np.ndarray) -> np.ndarray:
    """Compute PPG Signal Quality Index per beat via template correlation.

    Args:
        ppg: PPG signal (1-d array).
        fs: Sampling frequency in Hz.
        annotations: Systolic peak indices (sample positions).

    Returns:
        psqi: Array of per-beat correlation quality scores (0-1).
    """
    ann = annotations - 1  # Convert to 0-indexed
    if len(ann) < 2:
        return np.array([], dtype=float)
    template, valid = _use_template(ppg, ann, fs)

    c1 = np.full(len(ann) - 1, np.nan)
    psqi = np.full(len(ann) - 1, np.nan)

    for j in range(len(ann) - 1):
        beat_begin = ann[j]
        beat_end = ann[j + 1]
        if beat_end - beat_begin > 3 * fs:
            beat_end = beat_begin + 3 * fs

        t_len = len(template)
        if (beat_begin is None or beat_end is None or
            beat_begin + t_len > len(ppg) or
            beat_end > len(ppg) or
            beat_begin < 1):
            continue

        cc = np.corrcoef(template, ppg[beat_begin:beat_begin + t_len])
        c1[j] = max(cc[0, 1], 0)
        psqi[j] = c1[j]

    return psqi


def _use_template(
    wave: np.ndarray,
    annotation: np.ndarray,
    fs: int,
) -> tuple[np.ndarray, int]:
    """Create PPG waveform template from normal-length beats.

    Original by Qiao Li, February 21, 2011.

    Returns:
        (template, valid): Template array and validity flag (1=valid, 0=invalid).
    """
    hr_max = 300
    bb_interval_min = fs * 60 / hr_max
    hr_min = 20
    bb_interval_max = fs * 60 / hr_min
    normal_beat_percent_threshold = 0.5

    data = detrend(wave)
    y = correlate(data, data, 'full', method='fft')
    lenw = len(wave)
    lena = len(annotation)

    i = lenw
    locs = find_peaks(y[i:])[0]
    pks = y[locs]
    if len(pks) == 0:
        return np.array([]), 0

    max_v = max(pks)
    max_i = np.where(pks == max_v)[0][0]
    i = locs[max_i]

    cycle = fs
    if i < lenw - 1:
        cycle = i

    if lena < 2:
        return np.array([]), 0

    p0 = 1
    i = annotation[p0]
    temp_ahead = 0
    while i - temp_ahead < 1:
        p0 += 1
        if p0 > lena:
            return wave, 0
        i = annotation[p0]

    if p0 + 1 >= lena:
        return np.array([]), 0

    beat_interval = np.diff(annotation[p0:lena])
    median_bi = np.median(beat_interval)

    if not np.isnan(median_bi):
        temp_peak = abs(locs - median_bi)
        m = min(temp_peak)
        i = np.where(temp_peak == m)[0][0]
        cycle = locs[i] + 1
    else:
        return np.array([]), 0

    valid = 1
    if (cycle > bb_interval_max) or (cycle < bb_interval_min):
        return np.zeros(cycle), 0

    n = 0
    invalidn = 0
    currentbeatlength = annotation[p0 + 1] - annotation[p0]
    if currentbeatlength > 0:
        d1 = wave[i - temp_ahead:i + cycle]
        n = 1
    else:
        invalidn += 1
        d1 = np.zeros(cycle + temp_ahead)

    if p0 < lena - 1:
        i = annotation[p0]
        n = 1
        invalidn = 0
        while (i < lenw - cycle) and (p0 < lena - 1):
            currentbeatlength = annotation[p0 + 1] - annotation[p0]
            if currentbeatlength > 0:
                d1 = d1 + wave[i - temp_ahead:i + cycle]
                n += 1
            else:
                invalidn += 1
            p0 += 1
            i = annotation[p0]

        d1 = d1 / n
        if (n / (n + invalidn)) < normal_beat_percent_threshold:
            valid = 0
        else:
            valid = 0
    else:
        valid = 0

    return d1, valid
