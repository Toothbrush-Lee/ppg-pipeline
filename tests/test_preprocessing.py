"""Tests for ppg_pipeline.preprocessing — bandpass filter and derivatives."""

import numpy as np
import pytest
from ppg_pipeline.preprocessing import preprocess_ppg


class TestPreprocessing:
    """Test PPG preprocessing with synthetic signals."""

    @pytest.fixture
    def sine_signal(self):
        """60s of 100 Hz PPG-like sine + noise."""
        fs = 100.0
        t = np.arange(0, 60, 1 / fs)
        # Simulate ~60 BPM pulsatile content (1 Hz) on DC offset
        sig = 1000.0 + 200.0 * np.sin(2 * np.pi * 1.0 * t)
        sig += np.random.default_rng(42).normal(0, 10, len(t))
        return sig, fs

    def test_output_shapes(self, sine_signal):
        sig, fs = sine_signal
        filt, d1, d2, d3 = preprocess_ppg(sig, fs, filtering=True)

        assert len(filt) == len(sig)
        assert len(d1) == len(sig)
        assert len(d2) == len(sig)
        assert len(d3) == len(sig)

    def test_filtering_removes_dc(self, sine_signal):
        sig, fs = sine_signal
        filt, _, _, _ = preprocess_ppg(sig, fs, filtering=True)

        # After bandpass (0.5-12 Hz), DC should be near zero
        # Allow some margin for filter settling
        assert abs(filt.mean()) < 0.1 * np.abs(sig.mean())

    def test_no_filtering_preserves_signal(self, sine_signal):
        sig, fs = sine_signal
        filt, _, _, _ = preprocess_ppg(sig, fs, filtering=False)

        np.testing.assert_array_almost_equal(filt, sig)

    def test_derivatives_of_sine(self):
        """Derivative of sin(x) should approximate cos(x)."""
        fs = 100.0
        t = np.arange(0, 10, 1 / fs)
        sig = np.sin(2 * np.pi * 1.0 * t)

        _, d1, d2, d3 = preprocess_ppg(sig, fs, filtering=False)

        # np.gradient uses unit sample spacing, so amplitude = 2π·f/fs
        expected_amp = 2 * np.pi * 1.0 / fs
        mid = int(len(d1) * 0.2)
        actual_amp = np.std(d1[mid:-mid])  # trim edges
        assert 0.3 * expected_amp < actual_amp < 3.0 * expected_amp

    def test_custom_cutoffs(self):
        """Custom filter cutoff parameters should be accepted."""
        fs = 100.0
        t = np.arange(0, 10, 1 / fs)
        sig = 500.0 + 100.0 * np.sin(2 * np.pi * 1.0 * t)

        filt, _, _, _ = preprocess_ppg(
            sig, fs, filtering=True, f_low=0.3, f_high=8.0, order=3
        )
        assert filt.std() > 0

    def test_all_outputs_finite(self, sine_signal):
        sig, fs = sine_signal
        filt, d1, d2, d3 = preprocess_ppg(sig, fs, filtering=True)

        assert np.all(np.isfinite(filt))
        assert np.all(np.isfinite(d1))
        assert np.all(np.isfinite(d2))
        assert np.all(np.isfinite(d3))
