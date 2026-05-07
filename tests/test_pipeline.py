"""Integration tests for ppg_pipeline — end-to-end pipeline."""

import numpy as np
import pytest
from ppg_pipeline import (
    PPGSignal,
    FiducialPoints,
    PPGResult,
    BeatDetectorConfig,
    process_ppg,
    preprocess_ppg,
    get_ppg_sqi,
)
from ppg_pipeline.pipeline import Biomarkers


def make_clean_ppg(fs=100.0, duration=30, hr_bpm=70, noise_std=5):
    """Generate a clean synthetic PPG signal with Gaussian pulses."""
    t = np.arange(0, duration, 1 / fs)
    period = int(fs * 60 / hr_bpm)

    sig = np.zeros(len(t), dtype=float)
    rng = np.random.default_rng(42)

    for onset in range(0, len(t) - period, period):
        pulse_w = int(fs * 0.6)
        if onset + pulse_w >= len(sig):
            break
        x = np.linspace(-3, 3, pulse_w)
        # Main systolic wave
        sig[onset:onset + pulse_w] += 300 * np.exp(-0.5 * x ** 2)
        # Diastolic reflection
        sig[onset + pulse_w // 2:onset + pulse_w] += (
            80 * np.exp(-0.5 * ((x[pulse_w // 2:] - 1.2) / 0.5) ** 2)
        )

    sig += rng.normal(0, noise_std, len(t))
    return sig, fs, hr_bpm


class TestPPGSignal:
    """Tests for PPGSignal dataclass."""

    def test_creation(self):
        sig = PPGSignal(np.ones(100), fs=100.0, name="test")
        assert len(sig) == 100
        assert sig.fs == 100.0
        assert sig.name == "test"
        assert sig.start == 0

    def test_end_property(self):
        sig = PPGSignal(np.ones(100), fs=100.0, start=50)
        assert sig.end == 150

    def test_filt_populated_after_preprocessing(self):
        sig = PPGSignal(np.random.default_rng(42).normal(1000, 10, 500), fs=100.0)
        result = process_ppg(sig)
        assert result.signal.filt is not None
        assert result.signal.d1 is not None
        assert result.signal.d2 is not None
        assert result.signal.d3 is not None


class TestFiducialPoints:
    """Tests for FiducialPoints dataclass."""

    def test_hrv_computation(self):
        """HRV metrics should be computed from systolic peak intervals."""
        # Simulate ~60 BPM at 100 Hz
        sp = np.array([100, 200, 300, 400, 500], dtype=int)
        on = sp - 10
        fp = FiducialPoints(
            on=on, sp=sp,
            dn=sp + 25, dp=sp + 35,
        )
        hrv = fp.get_hrv(fs=100.0)
        assert 'hr_mean_bpm' in hrv
        assert 'sdnn_ms' in hrv
        assert 50 < hrv['hr_mean_bpm'] < 70  # ~60 BPM

    def test_n_beats(self):
        fp = FiducialPoints(
            on=np.array([0, 10, 20]), sp=np.array([5, 15, 25]),
            dn=np.array([7, 17, 27]), dp=np.array([8, 18, 28]),
        )
        assert fp.n_beats == 3

    def test_to_dict(self):
        fp = FiducialPoints(
            on=np.array([0, 10]), sp=np.array([5, 15]),
            dn=np.array([7, 17]), dp=np.array([8, 18]),
            u=np.array([3, 13]),
        )
        d = fp.to_dict()
        assert 'on' in d
        assert 'sp' in d
        assert 'u' in d
        assert d['u'] is not None

    def test_get_hr_instant(self):
        sp = np.array([100, 200, 300, 400], dtype=int)
        fp = FiducialPoints(on=sp - 5, sp=sp, dn=sp + 25, dp=sp + 35)
        hr = fp.get_hr_instant(fs=100.0)
        assert len(hr) == 3
        assert np.all(hr > 0)


class TestProcessPPG:
    """End-to-end pipeline integration tests."""

    def test_returns_ppg_result(self):
        sig_arr, fs, _ = make_clean_ppg(duration=15)
        ppg = PPGSignal(sig_arr, fs=fs, name="test")
        result = process_ppg(ppg)
        assert isinstance(result, PPGResult)

    def test_detects_beats(self):
        sig_arr, fs, _ = make_clean_ppg(duration=20, noise_std=1)
        ppg = PPGSignal(sig_arr, fs=fs, name="test")
        result = process_ppg(ppg)
        assert result.fiducials.n_beats > 0

    def test_beats_in_expected_range(self):
        """Beat count should approximately match the synthetic HR."""
        sig_arr, fs, hr = make_clean_ppg(duration=15, hr_bpm=70, noise_std=1)
        ppg = PPGSignal(sig_arr, fs=fs, name="test")
        result = process_ppg(ppg)
        expected = int(15 * hr / 60)
        n = result.fiducials.n_beats
        assert 0.4 * expected <= n <= 2.0 * expected, (
            f"Expected ~{expected} beats, got {n}"
        )

    def test_sqi_computed(self):
        sig_arr, fs, _ = make_clean_ppg(duration=20)
        ppg = PPGSignal(sig_arr, fs=fs, name="test")
        result = process_ppg(ppg)
        assert 0.0 <= result.sqi_mean <= 1.0

    def test_biomarkers_not_empty(self):
        sig_arr, fs, _ = make_clean_ppg(duration=20, noise_std=1)
        ppg = PPGSignal(sig_arr, fs=fs, name="test")
        result = process_ppg(ppg)
        stats = result.biomarkers.statistics
        # At least some biomarker categories should have data
        total = sum(len(v) for v in stats.values())
        assert total > 0, "No biomarker statistics computed"

    def test_biomarker_values_are_finite(self):
        sig_arr, fs, _ = make_clean_ppg(duration=20, noise_std=1)
        ppg = PPGSignal(sig_arr, fs=fs, name="test")
        result = process_ppg(ppg)
        for cat, cat_vals in result.biomarkers.values.items():
            for name, arr in cat_vals.items():
                valid = arr[~np.isnan(arr)]
                assert np.all(np.isfinite(valid)), f"{cat}/{name} has non-finite values"

    def test_custom_config(self):
        """Custom beat detector config should be accepted."""
        config = BeatDetectorConfig(fl=40, fh=180)
        sig_arr, fs, _ = make_clean_ppg(duration=15)
        ppg = PPGSignal(sig_arr, fs=fs, name="test")
        result = process_ppg(ppg, config=config)
        assert isinstance(result, PPGResult)

    def test_no_filtering_mode(self):
        """Pipeline should work without preprocessing filter."""
        sig_arr, fs, _ = make_clean_ppg(duration=15, noise_std=1)
        ppg = PPGSignal(sig_arr, fs=fs, name="test")
        result = process_ppg(ppg, filtering=False)
        assert result.fiducials.n_beats > 0

    def test_empty_signal_does_not_crash(self):
        """Very short signal should return gracefully."""
        sig = np.zeros(100)
        ppg = PPGSignal(sig, fs=100.0, name="empty")
        result = process_ppg(ppg)
        assert result.fiducials.n_beats == 0

    def test_fiducial_keys_available(self):
        sig_arr, fs, _ = make_clean_ppg(duration=20, noise_std=1)
        ppg = PPGSignal(sig_arr, fs=fs, name="test")
        result = process_ppg(ppg)
        fp = result.fiducials
        # After processing, fiducial arrays should be available
        assert fp.on is not None
        assert fp.sp is not None
        assert fp.dn is not None
        assert fp.dp is not None
