# SPDX-License-Identifier: MIT
"""PPG signal preprocessing — filtering and derivative computation.

Port of pyPPG.preproc with clean function signatures, no DotMap.
"""

import numpy as np
from scipy.signal import filtfilt, cheby2

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CHEBY_RIPPLE_DB = 20    # stopband attenuation (dB) for Chebyshev-II filter
MA_WIN_S = 0.02          # moving-average window for high-rate smoothing (seconds)
GRAD_SMOOTH_S = 0.01     # gradient smoothing window (seconds)


def preprocess_ppg(
    sig: np.ndarray,
    fs: float,
    *,
    filtering: bool = True,
    f_low: float = 0.5,
    f_high: float = 12.0,
    order: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Preprocess PPG signal: bandpass filter + compute 1st/2nd/3rd derivatives.

    Args:
        sig: Raw PPG signal (1-d array).
        fs: Sampling frequency in Hz.
        filtering: If True, apply Chebyshev-II bandpass filter.
        f_low: Low frequency cutoff for bandpass filter.
        f_high: High frequency cutoff for bandpass filter.
        order: Filter order.

    Returns:
        (filt_sig, filt_d1, filt_d2, filt_d3): Filtered signal and its 1st,
        2nd, and 3rd derivatives.
    """
    # --- Bandpass filtering ---
    if filtering:
        b, a = cheby2(order, 20, [f_low, f_high], 'bandpass', fs=fs)
        filt_sig = filtfilt(b, a, sig)

        # Moving average smoothing for high sample rates
        if fs >= 75:
            win = round(fs * 0.02)
            b_ma = np.ones(win) / win
            filt_sig = filtfilt(b_ma, 1, filt_sig)
    else:
        filt_sig = sig.astype(np.float64)

    # --- Derivatives ---
    if fs >= 150:
        # PPG' with smoothing
        win1 = round(fs * 0.01)
        b1 = np.ones(win1) / win1
        dx = np.gradient(sig)
        filt_d1 = filtfilt(b1, 1, dx)

        # PPG'' with smoothing
        # Note: original code applies B (0.02s window) to dx before gradient
        win_ma = round(fs * 0.02)
        b_ma = np.ones(win_ma) / win_ma
        dx_smoothed = filtfilt(b_ma, 1, dx)
        ddx = np.gradient(dx_smoothed)
        win2 = round(fs * 0.02)
        b2 = np.ones(win2) / win2
        filt_d2 = filtfilt(b2, 1, ddx)

        # PPG'''
        filt_d3 = np.gradient(ddx)
    else:
        filt_d1 = np.gradient(filt_sig)
        filt_d2 = np.gradient(filt_d1)
        filt_d3 = np.gradient(filt_d2)

    return filt_sig, filt_d1, filt_d2, filt_d3
