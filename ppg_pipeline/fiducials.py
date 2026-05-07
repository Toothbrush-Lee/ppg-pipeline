# SPDX-License-Identifier: MIT
"""PPG fiducial point detection beyond beat detection.

Covers: dicrotic notch, diastolic peak, 1st/2nd/3rd derivative fiducial points,
and post-detection correction.

Port of pyPPG.fiducials.FpCollection (methods beyond get_peak_onset).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import filtfilt, firls, find_peaks

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Dicrotic notch detection
NOTCH_LPF_CUTOFF_HZ = 20.0    # low-pass filter cutoff (Hz)
NOTCH_LPF_TRANSITION_HZ = 5.0 # transition bandwidth (Hz)
NOTCH_LPF_TAPS = 21           # FIR filter order
NOTCH_SHIFT_S = 0.026         # post-detection time shift (seconds)
DN_BETA = 5                   # tau exponent beta
DN_ALPHA_MIN = 1.5            # tau exponent alpha lower bound
DN_ALPHA_MAX = 4.5            # tau exponent alpha upper bound
TAU_WMAX_FALLBACK = 0.9       # fallback tau_wmax

# Diastolic peak
DIASTOLIC_FRACTION = 0.80     # fraction of beat interval for search window

# 1st derivative fiducials
V_SEARCH_FRACTION = 0.66      # fraction of beat for v-point search upper bound

# 2nd derivative fiducials
E_SEARCH_FRACTION = 0.60      # fraction of beat for e-point search upper bound
D2_END_FRACTION = 0.8         # fraction of signal for f-point fallback

# Fiducial correction
ONSET_CORR_WIN_S = 0.005      # onset correction window (seconds)
ONSET_A_CORR_WIN_S = 0.075    # a-wave onset correction window (seconds)
DN_PEAK_DIFF_THRESH_MS = 10   # minimum dn-dp difference (ms)
BEAT_FRACTION_080 = 0.80      # 80% of beat for w/f correction windows


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_fiducials(
    filt_sig: np.ndarray,
    filt_d1: np.ndarray,
    filt_d2: np.ndarray,
    filt_d3: np.ndarray,
    fs: float,
    peaks: np.ndarray,
    onsets: list[int],
    *,
    correct: bool = True,
) -> dict[str, np.ndarray]:
    """Extract all fiducial points for a PPG signal.

    Args:
        filt_sig: Filtered PPG signal.
        filt_d1: 1st derivative.
        filt_d2: 2nd derivative.
        filt_d3: 3rd derivative.
        fs: Sampling frequency in Hz.
        peaks: Systolic peak indices.
        onsets: Pulse onset indices.
        correct: Apply fiducial point correction.

    Returns:
        Dict with keys: on, sp, dn, dp, u, v, w, a, b, c, d, e, f, p1, p2.
        Each value is a 1-d array of fiducial point indices.
    """
    n_peaks = len(peaks)
    nan_arr = np.full(n_peaks, np.nan)

    # Dicrotic notch
    dn = _get_dicrotic_notch(filt_sig, fs, peaks, onsets)

    # 2nd derivative fiducials (needed by diastolic peak and 3rd derivative)
    drt2 = _get_2nd_drt_fiducials(filt_sig, filt_d2, filt_d3, fs, onsets, peaks)

    # Diastolic peak
    dp = _get_diastolic_peak(filt_sig, filt_d1, onsets, dn, drt2['e'])

    # 1st and 3rd derivative fiducials
    drt1 = _get_1st_drt_fiducials(filt_d1, fs, onsets)
    drt3 = _get_3rd_drt_fiducials(filt_d3, onsets, drt2)

    # Assemble
    result = {
        'on': np.array(onsets, dtype=float),
        'sp': np.array(peaks, dtype=float),
        'dn': np.array(dn, dtype=float),
        'dp': np.array(dp, dtype=float),
        **{k: v for k, v in drt1.items()},
        **{k: v for k, v in drt2.items()},
        **{k: v for k, v in drt3.items()},
    }

    # Pad shorter arrays to match
    max_len = max(len(v) for v in result.values())
    for key in result:
        if len(result[key]) < max_len:
            padded = np.full(max_len, np.nan)
            padded[:len(result[key])] = result[key]
            result[key] = padded

    # Correction
    if correct:
        result = _correct_fiducials(
            filt_sig, filt_d1, filt_d2, filt_d3, fs, result
        )

    return result


# ---------------------------------------------------------------------------
# Dicrotic notch
# ---------------------------------------------------------------------------

def _get_dicrotic_notch(
    filt_sig: np.ndarray,
    fs: float,
    peaks: np.ndarray,
    onsets: list[int],
) -> list[float]:
    """Detect dicrotic notch using weighted 2nd derivative and Hamming LPF."""
    dxx = np.diff(np.diff(filt_sig))

    # Hamming low-pass filter: 20 Hz cutoff, 5 Hz transition
    Fn = fs / 2
    FcU = NOTCH_LPF_CUTOFF_HZ
    FcD = FcU + NOTCH_LPF_TRANSITION_HZ
    n = NOTCH_LPF_TAPS
    f_bands = [0, FcU / Fn, FcD / Fn, 1]
    a_bands = [1, 1, 0, 0]
    b_firls = firls(n, f_bands, a_bands)
    lp_filt = filtfilt(b_firls, 1, dxx)

    n = min(len(onsets) - 1, len(peaks))
    if n <= 0:
        return []

    t_Pmax_arr = (peaks[:n] - onsets[:n]) / fs
    T_beat_arr = np.diff(onsets[:n + 1]) / fs

    def _t_wmax(i: int) -> float:
        if i < 3:
            HR = np.mean(np.diff(peaks)) / fs
            return -0.1 * HR + 0.45
        return np.mean(peaks[max(i - 3, 0):i] - onsets[max(i - 3, 0):i]) / fs

    dic_not = []
    for i in range(n):
        nth_beat = lp_filt[onsets[i]:onsets[i + 1]]
        i_Pmax = peaks[i] - onsets[i]
        t_Pmax = t_Pmax_arr[i]
        t = np.arange(len(nth_beat)) / fs
        T_beat = T_beat_arr[i]
        tau = (t - t_Pmax) / (T_beat - t_Pmax)
        tau[:i_Pmax] = 0
        beta = DN_BETA

        t_w = _t_wmax(i)
        tau_wmax = (t_w - t_Pmax) / (T_beat - t_Pmax) if t_w != T_beat else TAU_WMAX_FALLBACK

        alfa = (beta * tau_wmax - 2 * tau_wmax + 1) / (1 - tau_wmax)
        if alfa > DN_ALPHA_MAX or alfa < DN_ALPHA_MIN:
            HR = np.mean(np.diff(peaks)) / fs
            t_w = -0.1 * HR + 0.45
            tau_wmax = (t_w - t_Pmax) / (T_beat - t_Pmax)
            alfa = (beta * tau_wmax - 2 * tau_wmax + 1) / (1 - tau_wmax)

        if alfa > 1:
            w = tau ** (alfa - 1) * (1 - tau) ** (beta - 1)
        else:
            w = tau * (1 - tau) ** (beta - 1)

        pp = w * nth_beat
        pp = pp[~np.isnan(pp)]
        if len(pp) == 0:
            continue
        max_pp_i = np.argmax(pp)
        shift = int(fs * NOTCH_SHIFT_S)
        dic_not.append(max_pp_i + onsets[i] + shift)

    return dic_not


# ---------------------------------------------------------------------------
# Diastolic peak
# ---------------------------------------------------------------------------

def _get_diastolic_peak(
    filt_sig: np.ndarray,
    filt_d1: np.ndarray,
    onsets: list[int],
    dicrotic_notch: list[int],
    e_points: np.ndarray,
) -> list[float]:
    """Detect diastolic peak after the dicrotic notch."""
    result = np.full(len(dicrotic_notch), np.nan)

    for i in range(len(dicrotic_notch)):
        try:
            len_segments = np.diff(onsets) * DIASTOLIC_FRACTION
            end_segment = int(onsets[i] + len_segments[i])

            try:
                start_segment = int(dicrotic_notch[i])
                temp = filt_sig[start_segment:end_segment]
                max_locs, _ = find_peaks(temp)
                if len(max_locs) == 0:
                    start_segment = int(e_points[i])
                    temp = filt_d1[start_segment:end_segment]
                    max_locs, _ = find_peaks(temp)
            except (IndexError, ValueError):
                continue

            if len(max_locs) > 0:
                result[i] = max_locs[0] + start_segment
        except (IndexError, ValueError):
            pass

    return result.tolist()


# ---------------------------------------------------------------------------
# 1st derivative fiducial points: u, v, w
# ---------------------------------------------------------------------------

def _get_1st_drt_fiducials(
    filt_d1: np.ndarray,
    fs: float,
    onsets: list[int],
) -> dict[str, np.ndarray]:
    """Extract u, v, w from PPG' signal."""
    n = len(onsets) - 1
    if n <= 0:
        return {'u': np.array([]), 'v': np.array([]), 'w': np.array([])}
    u = np.full(n, np.nan)
    v = np.full(n, np.nan)
    w = np.full(n, np.nan)

    for i in range(n):
        try:
            segment = filt_d1[onsets[i]:onsets[i + 1]]

            # u: max between onset and next onset
            u[i] = np.argmax(segment) + onsets[i]

            # v: min between u and 66% of the beat
            v_ub = int((onsets[i + 1] - onsets[i]) * V_SEARCH_FRACTION + onsets[i])
            v[i] = np.argmin(filt_d1[int(u[i]):v_ub]) + int(u[i])

            # w: first peak after v
            temp = filt_d1[int(v[i]):onsets[i + 1]]
            peaks_w, _ = find_peaks(temp)
            w[i] = peaks_w[0] + int(v[i]) if len(peaks_w) > 0 else np.nan
        except (IndexError, ValueError):
            pass

    return {'u': u, 'v': v, 'w': w}


# ---------------------------------------------------------------------------
# 2nd derivative fiducial points: a, b, c, d, e, f
# ---------------------------------------------------------------------------

def _get_2nd_drt_fiducials(
    filt_sig: np.ndarray,
    filt_d2: np.ndarray,
    filt_d3: np.ndarray,
    fs: float,
    onsets: list[int],
    peaks: np.ndarray,
) -> dict[str, np.ndarray]:
    """Extract a, b, c, d, e, f from PPG'' signal."""
    n = len(onsets) - 1
    if n <= 0:
        return {'a': np.array([]), 'b': np.array([]), 'c': np.array([]),
                'd': np.array([]), 'e': np.array([]), 'f': np.array([])}
    a = np.full(n, np.nan)
    b = np.full(n, np.nan)
    c = np.full(n, np.nan)
    d = np.full(n, np.nan)
    e = np.full(n, np.nan)
    f = np.full(n, np.nan)

    for i in range(n):
        try:
            # a: max in ddx between onset and systolic peak
            temp_pk = np.argmax(filt_sig[onsets[i]:onsets[i + 1]]) + onsets[i]
            temp_seg = filt_d2[onsets[i]:temp_pk]
            max_locs, _ = find_peaks(temp_seg)
            a[i] = (max_locs[np.argmax(temp_seg[max_locs])] if len(max_locs) > 0 else np.argmax(temp_seg)) + onsets[i]

            # b: first min after a
            temp_seg = filt_d2[int(a[i]):onsets[i + 1]]
            min_locs, _ = find_peaks(-temp_seg)
            b[i] = min_locs[0] + int(a[i]) if len(min_locs) > 0 else np.nan

            # e: max between peak and 60% of beat
            e_lb = peaks[i]
            e_ub = int((onsets[i + 1] - onsets[i]) * E_SEARCH_FRACTION + onsets[i])
            temp_seg = filt_d2[int(e_lb):int(e_ub)]
            max_locs, _ = find_peaks(temp_seg)
            if len(max_locs) == 0:
                temp_seg = filt_d2[int(peaks[i]):onsets[i + 1]]
                max_locs, _ = find_peaks(temp_seg)
            e[i] = (max_locs[np.argmax(temp_seg[max_locs])] if len(max_locs) > 0 else np.argmax(temp_seg)) + e_lb

            # c: max between b and e (or inflection from dddx)
            temp_seg = filt_d2[int(b[i]):int(e[i])]
            max_locs, _ = find_peaks(temp_seg)
            if len(max_locs) > 0:
                c[i] = max_locs[0] + int(b[i])
            else:
                temp_seg3 = filt_d3[int(b[i]):int(e[i])]
                min_locs3, _ = find_peaks(-temp_seg3)
                if len(min_locs3) > 0:
                    c[i] = min_locs3[np.argmin(temp_seg3[min_locs3])] + int(b[i])
                else:
                    max_locs3, _ = find_peaks(temp_seg3)
                    c[i] = (max_locs3[0] if len(max_locs3) > 0 else np.argmax(temp_seg3)) + int(b[i])

            # d: min between c and e
            temp_seg = filt_d2[int(c[i]):int(e[i])]
            min_locs, _ = find_peaks(-temp_seg)
            d[i] = min_locs[np.argmin(temp_seg[min_locs])] + int(c[i]) if len(min_locs) > 0 else int(c[i])

            # f: first min after e
            temp_seg = filt_d2[int(e[i]):onsets[i + 1]]
            min_locs, _ = find_peaks(-temp_seg)
            if len(min_locs) > 0 and min_locs[0] < len(filt_d2) * 0.8:
                f[i] = min_locs[0] + int(e[i])
            else:
                f[i] = int(e[i])
        except (IndexError, ValueError):
            pass

    return {'a': a, 'b': b, 'c': c, 'd': d, 'e': e, 'f': f}


# ---------------------------------------------------------------------------
# 3rd derivative fiducial points: p1, p2
# ---------------------------------------------------------------------------

def _get_3rd_drt_fiducials(
    filt_d3: np.ndarray,
    onsets: list[int],
    drt2: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Extract p1, p2 from PPG''' signal."""
    n = len(onsets) - 1
    if n <= 0:
        return {'p1': np.array([]), 'p2': np.array([])}
    p1 = np.full(n, np.nan)
    p2 = np.full(n, np.nan)

    for i in range(n):
        try:
            # p1: first max after b-point
            b_vals = drt2['b'][(drt2['b'] > onsets[i]) & (drt2['b'] < onsets[i + 1])]
            ref_b = int(b_vals[0]) if len(b_vals) > 0 else onsets[i]

            temp = filt_d3[ref_b:onsets[i + 1]]
            max_locs, _ = find_peaks(temp)
            p1[i] = (max_locs[0] if len(max_locs) > 0 else np.argmax(temp)) + ref_b

            # p2: last min before d (or after c if c==d)
            ref_start = int(p1[i])
            c_vals = drt2['c'][(drt2['c'] > onsets[i]) & (drt2['c'] < onsets[i + 1])]
            d_vals = drt2['d'][(drt2['d'] > onsets[i]) & (drt2['d'] < onsets[i + 1])]

            if len(d_vals) > 0 and len(c_vals) > 0 and int(d_vals[0]) > int(c_vals[0]):
                ref_end = int(d_vals[0])
                min_ind = -1
            elif len(c_vals) > 0:
                ref_start = int(c_vals[0])
                ref_end = onsets[i + 1]
                min_ind = 0
            else:
                ref_end = onsets[i + 1]
                min_ind = 0

            temp = filt_d3[ref_start:ref_end]
            min_locs, _ = find_peaks(-temp)
            p2[i] = min_locs[min_ind] + ref_start if len(min_locs) > 0 else ref_end
        except (IndexError, ValueError):
            pass

    return {'p1': p1, 'p2': p2}


# ---------------------------------------------------------------------------
# Fiducial point correction
# ---------------------------------------------------------------------------

def _correct_fiducials(
    filt_sig: np.ndarray,
    filt_d1: np.ndarray,
    filt_d2: np.ndarray,
    filt_d3: np.ndarray,
    fs: float,
    fp: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Post-hoc correction of fiducial points."""
    fp = {k: np.asarray(v, dtype=float) for k, v in fp.items()}
    n = len(fp['on'])

    for i in range(n):
        _correct_onset(filt_sig, filt_d3, fs, fp, i)
        _correct_dn(filt_sig, filt_d3, fs, fp, i)
        _correct_vw(filt_d1, fp, i)
        _correct_w(filt_d1, fs, fp, i, n)
        _correct_f(filt_d2, fp, i, n)

    # Re-correct diastolic peak
    try:
        fp['dp'] = np.array(_get_diastolic_peak(
            filt_sig, filt_d1,
            [int(x) for x in fp['on'] if not np.isnan(x)],
            [int(x) for x in fp['dn'] if not np.isnan(x)],
            fp['e'],
        ))
    except (IndexError, ValueError):
        pass

    return fp


def _correct_onset(
    filt_sig: np.ndarray, filt_d3: np.ndarray, fs: float,
    fp: dict[str, np.ndarray], i: int,
) -> None:
    """Correct pulse onset using 3rd derivative near a-wave."""
    try:
        win_onr = int(fs * ONSET_CORR_WIN_S)
        win_onl = int(win_onr if fp['on'][i] > win_onr else fp['on'][i])
        min_loc = np.argmin(filt_sig[int(fp['on'][i]) + win_onl:int(fp['on'][i]) + win_onr]) + int(fp['on'][i])

        if fp['on'][i] != min_loc and not np.isnan(fp['a'][i]):
            win_a = int(min(fs * ONSET_A_CORR_WIN_S, fp['a'][i]))
            fp['on'][i] = np.argmax(filt_d3[int(fp['a'][i]) - win_a:int(fp['a'][i])]) + int(fp['a'][i]) - win_a
    except (IndexError, ValueError):
        pass


def _correct_dn(
    filt_sig: np.ndarray, filt_d3: np.ndarray, fs: float,
    fp: dict[str, np.ndarray], i: int,
) -> None:
    """Correct dicrotic notch position between systolic and diastolic peaks."""
    try:
        temp = filt_sig[int(fp['sp'][i]):int(fp['dp'][i])]
        min_dn = find_peaks(-temp)[0] + int(fp['sp'][i])
        diff_dn = abs(min_dn - fp['dp'][i])
        if len(min_dn) > 0 and np.any(diff_dn > round(fs / DN_PEAK_DIFF_THRESH_MS)):
            fp['dn'][i] = min_dn[0]
            try:
                strt = int(fp['sp'][i])
                stp = int(fp['f'][i])
                fp['dn'][i] = find_peaks(-filt_sig[strt:stp])[0][-1] + strt
                if fp['dn'][i] > min_dn[0]:
                    fp['dn'][i] = min_dn[0]
            except (IndexError, ValueError):
                try:
                    strt = int(fp['e'][i])
                    stp = int(fp['f'][i])
                    fp['dn'][i] = np.argmin(filt_d3[strt:stp]) + strt
                    if fp['dn'][i] > min_dn[0]:
                        fp['dn'][i] = min_dn[0]
                except (IndexError, ValueError):
                    pass
    except (IndexError, ValueError):
        pass


def _correct_vw(
    filt_d1: np.ndarray, fp: dict[str, np.ndarray], i: int,
) -> None:
    """Correct v and w points relative to u and e."""
    try:
        if not np.isnan(fp['v'][i]) and not np.isnan(fp['e'][i]) and fp['v'][i] > fp['e'][i]:
            fp['v'][i] = np.argmin(filt_d1[int(fp['u'][i]):int(fp['e'][i])]) + int(fp['u'][i])
            fp['w'][i] = find_peaks(filt_d1[int(fp['v'][i]):int(fp['f'][i])])[0][0] + int(fp['v'][i])
    except (IndexError, ValueError):
        pass


def _correct_w(
    filt_d1: np.ndarray, fs: float,
    fp: dict[str, np.ndarray], i: int, n: int,
) -> None:
    """Correct w point after dicrotic notch."""
    try:
        temp_end = int(np.diff(fp['on'][i:i + 2])[0] * BEAT_FRACTION_080) if i + 1 < n else 0
        temp_seg = filt_d1[int(fp['dn'][i]):int(fp['on'][i]) + temp_end]
        peaks_min = find_peaks(-temp_seg)[0]
        min_w = peaks_min[0] + int(fp['dn'][i]) if len(peaks_min) > 0 else 0

        if not np.isnan(fp['w'][i]) and not np.isnan(fp['e'][i]) and fp['w'][i] < fp['e'][i]:
            fp['w'][i] = np.argmax(filt_d1[int(fp['e'][i]):int(fp['f'][i])]) + int(fp['e'][i])

        if min_w > 0 and (np.isnan(fp['w'][i]) or fp['w'][i] > min_w):
            fp['w'][i] = min_w
    except (IndexError, ValueError):
        pass


def _correct_f(
    filt_d2: np.ndarray, fp: dict[str, np.ndarray], i: int, n: int,
) -> None:
    """Correct f point after e-point."""
    try:
        temp_end = int(np.diff(fp['on'][i:i + 2])[0] * BEAT_FRACTION_080) if i + 1 < n else 0
        temp_seg = filt_d2[int(fp['e'][i]):int(fp['on'][i]) + temp_end]
        min_f = np.argmin(temp_seg) + int(fp['e'][i])
        if not np.isnan(fp['w'][i]) and not np.isnan(fp['f'][i]) and fp['w'][i] > fp['f'][i]:
            fp['f'][i] = min_f
    except (IndexError, ValueError):
        pass
