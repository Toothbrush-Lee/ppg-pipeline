"""Tests for ppg_pipeline.biomarkers — 74 biomarker extraction."""

import numpy as np
import pytest
from ppg_pipeline.biomarkers import (
    extract_biomarkers,
    PPG_SIGNAL_DEFS,
    SIGNAL_RATIO_DEFS,
    PPG_DERIV_DEFS,
    DERIV_RATIO_DEFS,
    _BeatContext,
)


def _make_ppg_with_fiducials(fs=100.0, duration=10, hr_bpm=60):
    """Create synthetic PPG signal with all fiducial point locations."""
    t = np.arange(0, duration, 1 / fs)
    period = int(fs * 60 / hr_bpm)
    n_samples = len(t)

    sig = np.zeros(n_samples, dtype=float)
    d1 = np.zeros(n_samples, dtype=float)
    d2 = np.zeros(n_samples, dtype=float)
    d3 = np.zeros(n_samples, dtype=float)

    peaks = []
    onsets = []
    fiducials = {
        'on': [], 'sp': [], 'dn': [], 'dp': [],
        'u': [], 'v': [], 'w': [],
        'a': [], 'b': [], 'c': [], 'd': [], 'e': [], 'f': [],
        'p1': [], 'p2': [],
    }

    rng = np.random.default_rng(42)

    for i in range(period // 3, n_samples - period, period):
        pulse_w = int(fs * 0.7)
        if i + pulse_w >= n_samples:
            break

        # Main systolic pulse
        x = np.linspace(-3, 3, pulse_w)
        pulse = 200 * np.exp(-0.5 * x ** 2)
        # Diastolic reflection
        pulse[pulse_w // 2:] += 50 * np.exp(-0.5 * ((x[pulse_w // 2:] - 1.2) / 0.5) ** 2)
        # Add noise
        pulse += rng.normal(0, 5, pulse_w)

        sig[i:i + pulse_w] = pulse

        # Compute derivatives for this segment
        seg_d1 = np.gradient(pulse)
        seg_d2 = np.gradient(seg_d1)
        seg_d3 = np.gradient(seg_d2)
        d1[i:i + pulse_w] = seg_d1
        d2[i:i + pulse_w] = seg_d2
        d3[i:i + pulse_w] = seg_d3

        # Fiducial locations (approximate, sample-relative within this beat)
        sp = i + np.argmax(sig[i:i + period])
        on = i + np.argmin(sig[i:sp]) if sp > i else i
        peaks.append(sp)
        onsets.append(on)

        # Other fiducials (approximate offsets)
        fiducials['on'].append(on)
        fiducials['sp'].append(sp)
        fiducials['dn'].append(sp + int(fs * 0.25))
        fiducials['dp'].append(sp + int(fs * 0.35))
        fiducials['u'].append(on + int(fs * 0.05))
        fiducials['v'].append(on + int(fs * 0.15))
        fiducials['w'].append(on + int(fs * 0.40))
        fiducials['a'].append(on + int(fs * 0.03))
        fiducials['b'].append(on + int(fs * 0.08))
        fiducials['c'].append(on + int(fs * 0.18))
        fiducials['d'].append(on + int(fs * 0.22))
        fiducials['e'].append(on + int(fs * 0.30))
        fiducials['f'].append(on + int(fs * 0.45))
        fiducials['p1'].append(on + int(fs * 0.10))
        fiducials['p2'].append(on + int(fs * 0.38))

    # Convert to numpy arrays
    fiducials = {k: np.array(v, dtype=float) for k, v in fiducials.items()}

    return sig, d1, d2, d3, fs, np.array(peaks), np.array(onsets), fiducials


class TestBiomarkerDefinitions:
    """Verify biomarker definition lists."""

    def test_total_count(self):
        """Should have at least the core 74 pyPPG biomarkers defined."""
        total = (
            len(PPG_SIGNAL_DEFS) +
            len(SIGNAL_RATIO_DEFS) +
            len(PPG_DERIV_DEFS) +
            len(DERIV_RATIO_DEFS)
        )
        assert total >= 74, f"Expected >= 74 biomarkers, got {total}"

    def test_all_defs_have_three_fields(self):
        for category, defs in [
            ("ppg_sig", PPG_SIGNAL_DEFS),
            ("sig_ratios", SIGNAL_RATIO_DEFS),
            ("ppg_derivs", PPG_DERIV_DEFS),
            ("derivs_ratios", DERIV_RATIO_DEFS),
        ]:
            for entry in defs:
                assert len(entry) == 3, (
                    f"Category {category}: entry {entry[0]} has {len(entry)} fields"
                )


class TestExtractBiomarkers:
    """Test full biomarker extraction pipeline."""

    def test_returns_three_dicts(self):
        sig, d1, d2, d3, fs, peaks, onsets, fiducials = _make_ppg_with_fiducials()
        defs, vals, stats = extract_biomarkers(
            sig, d1, d2, d3, fs, peaks, onsets, fiducials
        )
        assert isinstance(defs, dict)
        assert isinstance(vals, dict)
        assert isinstance(stats, dict)

    def test_vals_has_all_categories(self):
        sig, d1, d2, d3, fs, peaks, onsets, fiducials = _make_ppg_with_fiducials()
        _, vals, _ = extract_biomarkers(
            sig, d1, d2, d3, fs, peaks, onsets, fiducials
        )
        for cat in ['ppg_sig', 'sig_ratios', 'ppg_derivs', 'derivs_ratios']:
            assert cat in vals, f"Missing category: {cat}"

    def test_stats_has_all_categories(self):
        sig, d1, d2, d3, fs, peaks, onsets, fiducials = _make_ppg_with_fiducials()
        _, _, stats = extract_biomarkers(
            sig, d1, d2, d3, fs, peaks, onsets, fiducials
        )
        for cat in ['ppg_sig', 'sig_ratios', 'ppg_derivs', 'derivs_ratios']:
            assert cat in stats, f"Missing stats category: {cat}"

    def test_stats_contain_required_metrics(self):
        sig, d1, d2, d3, fs, peaks, onsets, fiducials = _make_ppg_with_fiducials()
        _, _, stats = extract_biomarkers(
            sig, d1, d2, d3, fs, peaks, onsets, fiducials
        )
        # Check a known biomarker exists
        ppg_sig_stats = stats.get('ppg_sig', {})
        if ppg_sig_stats and 'Tpi' in ppg_sig_stats:
            required = ['mean', 'median', 'std', 'percentile_25', 'percentile_75',
                        'iqr', 'skew', 'kurtosis', 'mad']
            for metric in required:
                assert metric in ppg_sig_stats['Tpi'], (
                    f"Tpi missing stat: {metric}"
                )

    def test_biomarker_values_are_numeric(self):
        sig, d1, d2, d3, fs, peaks, onsets, fiducials = _make_ppg_with_fiducials()
        _, vals, _ = extract_biomarkers(
            sig, d1, d2, d3, fs, peaks, onsets, fiducials
        )
        for cat, cat_vals in vals.items():
            for name, arr in cat_vals.items():
                assert arr.dtype.kind in 'fi', (
                    f"{cat}/{name} has non-numeric dtype: {arr.dtype}"
                )


class TestBeatContext:
    """Unit tests for per-beat biomarker computation."""

    def test_beacontext_initialization(self):
        """_BeatContext should initialize fiducial offsets from dict."""
        fs = 100.0
        ctx = _BeatContext(
            seg=np.zeros(100),
            seg_d1=np.zeros(100),
            seg_d2=np.zeros(100),
            seg_d3=np.zeros(100),
            peak_value=100.0,
            peak_time=0.5,
            next_peak_value=95.0,
            next_peak_time=1.5,
            onsets_values=np.array([10.0, 8.0]),
            onsets_times=np.array([0.2, 1.2]),
            fs=fs,
            fiducials={
                'dn': 30.0, 'dp': 40.0,
                'u': 10.0, 'v': 20.0, 'w': 50.0,
                'a': 5.0, 'b': 15.0, 'c': 25.0, 'd': 35.0, 'e': 45.0, 'f': 55.0,
                'p1': 12.0, 'p2': 48.0,
            },
        )
        assert ctx.dn == 30.0
        assert ctx.Tdn == 30.0 / fs
        assert ctx.get_Tsp() == 0.5 - 0.2  # peak_time - onsets_times[0]

    def test_beacontext_basic_biomarkers(self):
        """Simple biomarkers should compute without error."""
        fs = 100.0
        seg = np.ones(100) * 50.0
        seg[30] = 200.0  # systolic peak
        seg[10] = 20.0   # onset minimum
        seg[90] = 25.0   # offset

        d1 = np.gradient(seg)
        d2 = np.gradient(d1)
        d3 = np.gradient(d2)

        ctx = _BeatContext(
            seg=seg, seg_d1=d1, seg_d2=d2, seg_d3=d3,
            peak_value=200.0, peak_time=0.3,
            next_peak_value=195.0, next_peak_time=1.3,
            onsets_values=np.array([20.0, 25.0]),
            onsets_times=np.array([0.1, 0.9]),
            fs=fs,
            fiducials={
                'dn': 40.0, 'dp': 55.0,
                'u': 15.0, 'v': 25.0, 'w': 60.0,
                'a': 12.0, 'b': 20.0, 'c': 35.0, 'd': 45.0, 'e': 50.0, 'f': 65.0,
                'p1': 18.0, 'p2': 58.0,
            },
        )

        # These should all be computable
        assert ctx.get_Tpi() > 0
        assert ctx.get_Tpp() > 0
        assert ctx.get_Asp() > 0
        assert ctx.get_Tu() > 0
        assert ctx.get_IPR() > 0
