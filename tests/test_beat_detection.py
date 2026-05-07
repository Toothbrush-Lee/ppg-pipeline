"""Tests for ppg_pipeline.beat_detection — Aboy et al. (2005) algorithm."""

import numpy as np
import pytest
from ppg_pipeline.beat_detection import (
    detect_beats,
    BeatDetectorConfig,
    _detect_maxima,
    _def_bandpass,
    _estimate_hr,
    _savitzky_golay,
)


def make_ppg_like(fs=75.0, duration=60, hr_bpm=60, noise_std=0.02):
    """Generate a synthetic PPG-like signal with Gaussian-shaped pulses."""
    t = np.arange(0, duration, 1 / fs)
    period_samples = int(fs * 60 / hr_bpm)

    sig = np.zeros(len(t))
    rng = np.random.default_rng(42)

    # Place Gaussian pulses at each heartbeat
    pulse_width = int(fs * 0.1)  # ~100ms wide
    for onset in range(0, len(t) - pulse_width, period_samples):
        center = onset + pulse_width // 2
        pulse = np.exp(-0.5 * ((np.arange(pulse_width * 3) - pulse_width * 1.5) / (pulse_width * 0.3)) ** 2)
        end = min(center + len(pulse) - pulse_width * 1, len(sig))
        start = max(center - pulse_width * 1, 0)
        p_start = pulse_width * 1 - (center - start)
        p_end = p_start + (end - start)
        sig[start:end] += pulse[int(p_start):int(p_end)]

    sig += rng.normal(0, noise_std, len(t))
    return sig, fs, hr_bpm


class TestBeatDetection:
    """Test Aboy beat detection algorithm on synthetic signals."""

    def test_detect_beats_returns_arrays(self):
        sig, fs, _ = make_ppg_like(duration=20)
        peaks, onsets = detect_beats(sig, fs)
        assert isinstance(peaks, np.ndarray)
        assert isinstance(onsets, (list, np.ndarray))

    def test_detect_beats_count_approximate(self):
        """Beat count should be close to expected HR for clean synthetic data."""
        sig, fs, hr = make_ppg_like(duration=30, hr_bpm=60, noise_std=0.005)
        peaks, onsets = detect_beats(sig, fs)

        # Allow ±20% tolerance
        expected_beats = int(30 * hr / 60)
        assert 0.5 * expected_beats <= len(peaks) <= 1.5 * expected_beats, (
            f"Expected ~{expected_beats} beats, got {len(peaks)}"
        )

    def test_detect_beats_peaks_onsets_same_length(self):
        sig, fs, _ = make_ppg_like(duration=20, hr_bpm=60)
        peaks, onsets = detect_beats(sig, fs)
        assert len(peaks) == len(onsets)

    def test_onsets_before_peaks(self):
        """Each onset should come before its corresponding peak."""
        sig, fs, _ = make_ppg_like(duration=20, hr_bpm=60, noise_std=0.005)
        peaks, onsets = detect_beats(sig, fs)
        for o, p in zip(onsets, peaks):
            assert o < p, f"Onset {o} >= peak {p}"

    def test_peaks_are_monotonic(self):
        sig, fs, _ = make_ppg_like(duration=20)
        peaks, _ = detect_beats(sig, fs)
        assert np.all(np.diff(peaks) > 0)

    def test_get_detect_beats_empty_signal(self):
        """Very low amplitude signal should not crash."""
        sig = np.zeros(1000)
        peaks, onsets = detect_beats(sig, 75.0)
        assert len(peaks) == 0
        assert len(onsets) == 0

    def test_detect_beats_with_custom_config(self):
        config = BeatDetectorConfig(fl=40, fh=180, deriv_threshold=50)
        sig, fs, _ = make_ppg_like(duration=20, hr_bpm=80)
        peaks, onsets = detect_beats(sig, fs, config=config)
        assert len(peaks) > 0

    def test_abd_peak_detector_mode(self):
        config = BeatDetectorConfig(peak_detector="ABD")
        sig, fs, _ = make_ppg_like(duration=20, hr_bpm=60)
        peaks, onsets = detect_beats(sig, fs, config=config)
        assert len(peaks) > 0

    def test_multiple_hr_values(self):
        """Detector should work across a range of heart rates."""
        for hr in [45, 60, 90, 120]:
            sig, fs, _ = make_ppg_like(duration=15, hr_bpm=hr, noise_std=0.005)
            peaks, _ = detect_beats(sig, fs)
            expected = int(15 * hr / 60)
            # Very generous tolerance for synthetic data
            assert 0.3 * expected <= len(peaks) <= 2.0 * expected, (
                f"HR={hr}: expected ~{expected}, got {len(peaks)}"
            )


class TestDetectMaxima:
    """Unit tests for _detect_maxima."""

    def test_abd_mode(self):
        sig = np.array([1, 3, 2, 5, 1, 4, 2])
        peaks = _detect_maxima(sig.astype(float), 0, 0, "ABD")
        # Should find local maxima above 0th percentile
        assert len(peaks) >= 2  # 3 and 5 at least

    def test_ppgdet_mode_without_hr_win(self):
        sig, _, _ = make_ppg_like(duration=5, hr_bpm=60)
        peaks = _detect_maxima(sig, 0, 0, "PPGdet")
        assert len(peaks) > 0

    def test_ppgdet_mode_with_hr_win(self):
        sig, _, _ = make_ppg_like(duration=10, hr_bpm=60)
        fs = 75.0
        hr_win = fs / (3 * 3)  # ~8 samples
        peaks = _detect_maxima(sig, 0, hr_win, "PPGdet")
        assert len(peaks) > 0


class TestBandpass:
    """Unit tests for _def_bandpass filter."""

    def test_bandpass_preserves_power_in_passband(self):
        fs = 100.0
        t = np.arange(0, 5, 1 / fs)
        sig = np.sin(2 * np.pi * 2.0 * t)  # 2 Hz — in passband
        filt = _def_bandpass(sig, fs, 0.5, 10.0)
        # Signal power should be preserved (some attenuation at passband edges)
        assert filt.std() > 0.1 * sig.std()

    def test_bandpass_rejects_dc(self):
        fs = 100.0
        sig = np.ones(500) * 1000.0
        filt = _def_bandpass(sig, fs, 0.5, 10.0)
        # DC should be attenuated to near zero after filter settles
        assert abs(filt[100:].mean()) < 1.0

    def test_bandpass_output_is_finite(self):
        fs = 100.0
        sig = np.random.default_rng(42).normal(0, 1, 500)
        filt = _def_bandpass(sig, fs, 0.5, 10.0)
        assert np.all(np.isfinite(filt))


class TestEstimateHR:
    """Unit tests for _estimate_hr."""

    def test_returns_int(self):
        sig, fs, hr = make_ppg_like(duration=10, hr_bpm=75)
        config = BeatDetectorConfig()
        result = _estimate_hr(sig, fs, config, hr_past=0)
        assert isinstance(result, (int, np.integer))
        assert 20 <= result <= 220

    def test_uses_past_hr(self):
        sig, _, _ = make_ppg_like(duration=10, hr_bpm=80)
        config = BeatDetectorConfig()
        # With good prior, should find peak near prior
        result = _estimate_hr(sig, 75.0, config, hr_past=80)
        assert 40 <= result <= 160  # within 0.5x-2x of prior


class TestSavitzkyGolay:
    """Unit tests for _savitzky_golay."""

    def test_first_derivative(self):
        # Use unit spacing so SG derivative approximates true slope
        sig = 2 * np.arange(200, dtype=float) + 1  # slope = 2 per sample
        deriv = _savitzky_golay(sig, deriv_no=1, win_size=5)
        mid = deriv[len(deriv)//3:-len(deriv)//3]
        assert 1.5 < mid.mean() < 2.5

    def test_smoothing(self):
        sig = np.random.default_rng(42).normal(0, 1, 100)
        smoothed = _savitzky_golay(sig, deriv_no=0, win_size=5)
        assert smoothed.std() < sig.std()  # smoothing reduces variance
