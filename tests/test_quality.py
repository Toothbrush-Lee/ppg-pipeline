"""Tests for ppg_pipeline.quality — SQI calculation."""

import numpy as np
import pytest
from ppg_pipeline.quality import get_ppg_sqi


def _make_beat_template(fs=100, duration=5, hr_bpm=60):
    """Generate a clean PPG signal with known beat positions."""
    t = np.arange(0, duration, 1 / fs)
    period = int(fs * 60 / hr_bpm)
    sig = np.zeros(len(t), dtype=float)
    peaks = []

    for i in range(period // 4, len(t) - period, period):
        pulse_w = int(fs * 0.5)
        if i + pulse_w >= len(sig):
            break
        x = np.linspace(-3, 3, pulse_w)
        sig[i:i + pulse_w] += 200 * np.exp(-0.5 * x ** 2)
        peaks.append(i + np.argmax(sig[i:i + period]))

    return sig, fs, np.array(peaks)


class TestPPGSQI:
    """Test PPG Signal Quality Index."""

    def test_returns_numpy_array(self):
        sig, fs, peaks = _make_beat_template()
        sqi = get_ppg_sqi(sig, fs, peaks)
        assert isinstance(sqi, np.ndarray)

    def test_length_matches_beats(self):
        sig, fs, peaks = _make_beat_template()
        sqi = get_ppg_sqi(sig, fs, peaks)
        # One SQI value per beat (n-1 for n peaks)
        assert len(sqi) == len(peaks) - 1

    def test_sqi_values_between_0_and_1(self):
        sig, fs, peaks = _make_beat_template()
        sqi = get_ppg_sqi(sig, fs, peaks)
        valid = sqi[~np.isnan(sqi)]
        if len(valid) > 0:
            assert np.all(valid >= 0), f"Negative SQI: {valid.min()}"
            assert np.all(valid <= 1), f"SQI > 1: {valid.max()}"

    def test_noisy_signal_lower_sqi(self):
        """Noisier signal should have lower SQI on average."""
        rng = np.random.default_rng(42)
        sig, fs, peaks = _make_beat_template(duration=10)

        sqi_clean = get_ppg_sqi(sig, fs, peaks)
        sig_noisy = sig + rng.normal(0, 50, len(sig))
        sqi_noisy = get_ppg_sqi(sig_noisy, fs, peaks)

        mean_clean = np.nanmean(sqi_clean)
        mean_noisy = np.nanmean(sqi_noisy)
        assert mean_noisy <= mean_clean, (
            f"Clean SQI={mean_clean:.3f}, Noisy SQI={mean_noisy:.3f}"
        )

    def test_empty_annotations(self):
        sig = np.random.default_rng(42).normal(0, 1, 1000)
        sqi = get_ppg_sqi(sig, 100, np.array([]))
        assert len(sqi) == 0

    def test_single_beat(self):
        sig, fs, peaks = _make_beat_template()
        sqi = get_ppg_sqi(sig, fs, peaks[:2])  # only 2 peaks = 1 beat
        assert len(sqi) == 1
