"""Tests for ppg_pipeline.fiducials — dicrotic notch, diastolic peak, derivatives."""

import numpy as np
import pytest
from ppg_pipeline.fiducials import (
    extract_fiducials,
    _get_dicrotic_notch,
    _get_diastolic_peak,
    _get_1st_drt_fiducials,
    _get_2nd_drt_fiducials,
)


def _make_test_ppg(fs=100.0, duration=10, hr_bpm=60):
    """Create a synthetic PPG signal with known peaks and onsets."""
    t = np.arange(0, duration, 1 / fs)
    period = int(fs * 60 / hr_bpm)
    sig = np.zeros(len(t), dtype=float)

    peaks = []
    onsets_list = []

    for i in range(period // 3, len(t) - period, period):
        # Create a pulse: Gaussian-shaped systolic peak + smaller diastolic bump
        pulse_w = int(fs * 0.7)  # ~700ms pulse
        if i + pulse_w >= len(sig):
            break

        x = np.linspace(-3, 3, pulse_w)
        # Main systolic wave
        sig[i:i + pulse_w] += 200 * np.exp(-0.5 * x ** 2)
        # Diastolic reflection (smaller, later bump)
        sig[i + pulse_w // 2:i + pulse_w] += 50 * np.exp(-0.5 * ((x[pulse_w // 2:] - 1.5) / 0.5) ** 2)

        # Record peak location (max in this pulse)
        peak_i = i + np.argmax(sig[i:i + period])
        peaks.append(peak_i)

        # Onset = local minimum before peak
        search_end = max(i, peak_i - int(fs * 0.05))
        onset_i = i + np.argmin(sig[i:search_end]) if search_end > i else i
        onsets_list.append(int(onset_i))

    peaks = np.array(peaks, dtype=int)
    onsets_list = list(onsets_list)

    # Compute derivatives
    d1 = np.gradient(sig)
    d2 = np.gradient(d1)
    d3 = np.gradient(d2)

    return sig, d1, d2, d3, fs, peaks, onsets_list


class TestExtractFiducials:
    """Test full fiducial point extraction."""

    def test_returns_dict_with_expected_keys(self):
        sig, d1, d2, d3, fs, peaks, onsets = _make_test_ppg()
        result = extract_fiducials(
            sig, d1, d2, d3, fs, peaks, onsets, correct=False
        )

        for key in ['on', 'sp', 'dn', 'dp', 'u', 'v', 'w', 'a', 'b', 'c', 'd', 'e', 'f', 'p1', 'p2']:
            assert key in result, f"Missing key: {key}"

    def test_all_arrays_same_length(self):
        sig, d1, d2, d3, fs, peaks, onsets = _make_test_ppg()
        result = extract_fiducials(
            sig, d1, d2, d3, fs, peaks, onsets, correct=False
        )
        lengths = {k: len(v) for k, v in result.items()}
        assert len(set(lengths.values())) == 1, f"Mismatched lengths: {lengths}"

    def test_onset_and_peak_arrays_match_input(self):
        sig, d1, d2, d3, fs, peaks, onsets = _make_test_ppg()
        result = extract_fiducials(
            sig, d1, d2, d3, fs, peaks, onsets, correct=False
        )
        np.testing.assert_array_equal(result['on'][:len(onsets)], np.array(onsets, dtype=float))
        np.testing.assert_array_equal(result['sp'][:len(peaks)], np.array(peaks, dtype=float))

    def test_with_correction(self):
        sig, d1, d2, d3, fs, peaks, onsets = _make_test_ppg()
        result = extract_fiducials(
            sig, d1, d2, d3, fs, peaks, onsets, correct=True
        )
        # Should complete without error and still have all keys
        for key in ['on', 'sp', 'dn', 'dp']:
            assert key in result

    def test_handle_mismatched_peaks_onsets(self):
        """Should handle cases where peaks and onsets differ in length."""
        sig, d1, d2, d3, fs, peaks, onsets = _make_test_ppg()
        # Remove last onset to create mismatch
        result = extract_fiducials(
            sig, d1, d2, d3, fs, peaks, onsets[:-1], correct=False
        )
        assert 'dn' in result

    def test_empty_input(self):
        """Empty input should return empty arrays without crashing."""
        sig = np.zeros(100)
        d1 = np.zeros(100)
        d2 = np.zeros(100)
        d3 = np.zeros(100)
        result = extract_fiducials(
            sig, d1, d2, d3, 100.0, np.array([]), [], correct=False
        )
        assert len(result['dn']) == 0 or all(np.isnan(result['dn']))


class TestDicroticNotch:
    """Unit tests for dicrotic notch detection."""

    def test_returns_list(self):
        sig, _, _, _, fs, peaks, onsets = _make_test_ppg()
        notches = _get_dicrotic_notch(sig, fs, peaks, onsets)
        assert isinstance(notches, list)

    def test_notches_between_peak_and_onset(self):
        sig, _, _, _, fs, peaks, onsets = _make_test_ppg()
        notches = _get_dicrotic_notch(sig, fs, peaks, onsets)

        for i, dn in enumerate(notches):
            if i < len(peaks) and i + 1 < len(onsets):
                # Dicrotic notch should be after systolic peak
                assert dn > peaks[i], f"Notch {dn} <= peak {peaks[i]}"
                # And before next onset (usually)
                assert dn < onsets[i + 1] + fs * 0.1, (
                    f"Notch {dn} >> next onset {onsets[i+1]}"
                )


class TestDiastolicPeak:
    """Unit tests for diastolic peak detection."""

    def test_smoke(self):
        sig, d1, _, _, fs, peaks, onsets = _make_test_ppg()
        e_points = np.full(len(peaks), peaks[0] + 10) if len(peaks) > 0 else np.array([])
        result = _get_diastolic_peak(sig, d1, onsets, [100, 120], e_points)
        assert isinstance(result, list)


class TestFirstDerivativeFiducials:
    """Unit tests for 1st derivative fiducial points."""

    def test_u_v_w_shape(self):
        sig, d1, _, _, fs, peaks, onsets = _make_test_ppg()
        result = _get_1st_drt_fiducials(d1, fs, onsets)
        n = len(onsets) - 1
        assert len(result['u']) == n
        assert len(result['v']) == n
        assert len(result['w']) == n


class TestSecondDerivativeFiducials:
    """Unit tests for 2nd derivative fiducial points."""

    def test_a_b_c_d_e_f_shape(self):
        sig, _, d2, d3, fs, peaks, onsets = _make_test_ppg()
        result = _get_2nd_drt_fiducials(sig, d2, d3, fs, onsets, peaks)
        n = len(onsets) - 1
        for key in ['a', 'b', 'c', 'd', 'e', 'f']:
            assert len(result[key]) == n, f"{key} has wrong length"
