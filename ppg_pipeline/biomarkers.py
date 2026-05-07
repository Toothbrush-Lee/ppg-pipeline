# SPDX-License-Identifier: MIT
"""PPG biomarker extraction — 74 morphological, timing, and ratio features.

Port of pyPPG.ppg_bm with clean NumPy 2.0+ compatibility, no DotMap, no exec().
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy import stats as sp_stats


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ADP_PAD_SAMPLES = 20   # extra samples for diastolic peak amplitude lookup
AUC_SCALE = 10         # normalisation factor for AUCpi / AUCsys


# ---------------------------------------------------------------------------
# Biomarker definitions (74 features across 4 categories)
# ---------------------------------------------------------------------------

# Each definition is a (name, description, unit) tuple.
PPG_SIGNAL_DEFS: list[tuple[str, str, str]] = [
    ("Tpi",   "Pulse interval, the time between the pulse onset and pulse offset", "s"),
    ("Tpp",   "Peak-to-peak interval, the time between two consecutive systolic peaks", "s"),
    ("Tsys",  "Systolic time, the time between the pulse onset and dicrotic notch", "s"),
    ("Tdia",  "Diastolic time, the time is between the dicrotic notch and pulse offset", "s"),
    ("Tsp",   "Systolic peak time, the time between the pulse onset and systolic peak", "s"),
    ("Tdp",   "Diastolic peak time, the time between the pulse onset and diastolic peak", "s"),
    ("deltaT","Time delay, the time between the systolic peak and diastolic peak", "s"),
    ("Tsw10", "Systolic width, the width at 10% of the systolic peak amplitude", "s"),
    ("Tsw25", "Systolic width, the width at 25% of the systolic peak amplitude", "s"),
    ("Tsw33", "Systolic width, the width at 33% of the systolic peak amplitude", "s"),
    ("Tsw50", "Systolic width, the width at 50% of the systolic peak amplitude", "s"),
    ("Tsw66", "Systolic width, the width at 66% of the systolic peak amplitude", "s"),
    ("Tsw75", "Systolic width, the width at 75% of the systolic peak amplitude", "s"),
    ("Tsw90", "Systolic width, the width at 90% of the systolic peak amplitude", "s"),
    ("Tdw10", "Diastolic width, the width at 10% of the systolic peak amplitude", "s"),
    ("Tdw25", "Diastolic width, the width at 25% of the systolic peak amplitude", "s"),
    ("Tdw33", "Diastolic width, the width at 33% of the systolic peak amplitude", "s"),
    ("Tdw50", "Diastolic width, the width at 50% of the systolic peak amplitude", "s"),
    ("Tdw66", "Diastolic width, the width at 66% of the systolic peak amplitude", "s"),
    ("Tdw75", "Diastolic width, the width at 75% of the systolic peak amplitude", "s"),
    ("Tdw90", "Diastolic width, the width at 90% of the systolic peak amplitude", "s"),
    ("Tpw10", "Pulse width, the sum of the systolic and diastolic width at 10%", "s"),
    ("Tpw25", "Pulse width, the sum of the systolic and diastolic width at 25%", "s"),
    ("Tpw33", "Pulse width, the sum of the systolic and diastolic width at 33%", "s"),
    ("Tpw50", "Pulse width, the sum of the systolic and diastolic width at 50%", "s"),
    ("Tpw66", "Pulse width, the sum of the systolic and diastolic width at 66%", "s"),
    ("Tpw75", "Pulse width, the sum of the systolic and diastolic width at 75%", "s"),
    ("Tpw90", "Pulse width, the sum of the systolic and diastolic width at 90%", "s"),
    ("Asp",   "Systolic peak amplitude, the difference in amplitude between the pulse onset and systolic peak", "nu"),
    ("Adn",   "Dicrotic notch amplitude, the difference in amplitude between the pulse onset and dicrotic notch", "nu"),
    ("Adp",   "Diastolic peak amplitude, the difference in amplitude between the pulse onset and diastolic peak", "nu"),
    ("Aoff",  "Pulse onset amplitude, the difference in amplitude between the pulse onset and pulse offset", "nu"),
    ("AUCpi", "Area under pulse interval curve", "nu"),
    ("AUCsys","Area under systolic curve", "nu"),
    ("AUCdia","Area under diastolic curve", "nu"),
]

SIGNAL_RATIO_DEFS: list[tuple[str, str, str]] = [
    ("IPR",          "Instantaneous pulse rate, 60 / Tpi", "%"),
    ("Tsys/Tdia",    "Ratio of the systolic time vs. the diastolic time", "%"),
    ("Tpw25/Tpi",    "Ratio of the pulse width at 25% vs. the pulse interval", "%"),
    ("Tpw50/Tpi",    "Ratio of the pulse width at 50% vs. the pulse interval", "%"),
    ("Tpw75/Tpi",    "Ratio of the pulse width at 75% vs. the pulse interval", "%"),
    ("Tpw25/Tsp",    "Ratio of the pulse width at 25% vs. the systolic peak time", "%"),
    ("Tpw50/Tsp",    "Ratio of the pulse width at 50% vs. the systolic peak time", "%"),
    ("Tpw75/Tsp",    "Ratio of the pulse width at 75% vs. the systolic peak time", "%"),
    ("Tdw10/Tsw10",  "Ratio of the diastolic width vs. the systolic width at 10%", "%"),
    ("Tdw25/Tsw25",  "Ratio of the diastolic width vs. the systolic width at 25%", "%"),
    ("Tdw33/Tsw33",  "Ratio of the diastolic width vs. the systolic width at 33%", "%"),
    ("Tdw50/Tsw50",  "Ratio of the diastolic width vs. the systolic width at 50%", "%"),
    ("Tdw66/Tsw66",  "Ratio of the diastolic width vs. the systolic width at 66%", "%"),
    ("Tdw75/Tsw75",  "Ratio of the diastolic width vs. the systolic width at 75%", "%"),
    ("Tdw90/Tsw90",  "Ratio of the diastolic width vs. the systolic width at 90%", "%"),
    ("Tsp/Tpi",      "Ratio of the systolic peak time vs. the pulse interval", "%"),
    ("Asp/Aoff",     "Ratio of the systolic peak amplitude vs. the pulse offset amplitude", "%"),
    ("Adp/Asp",      "Reflection index, diastolic peak amplitude vs. systolic peak amplitude", "%"),
    ("IPA",          "Inflection point area, AUCdia / AUCsys", "nu"),
    ("Tsp/Asp",      "Ratio of the systolic peak time vs. the systolic peak amplitude", "nu"),
    ("Asp/deltaT",   "Stiffness index, systolic peak amplitude vs. time delay", "nu"),
    ("Asp/(Tpi-Tsp)","Ratio of systolic peak amplitude vs. (pulse interval - systolic peak time)", "nu"),
]

PPG_DERIV_DEFS: list[tuple[str, str, str]] = [
    ("Tu",       "u-point time, the time between the pulse onset and u-point", "s"),
    ("Tv",       "v-point time, the time between the pulse onset and v-point", "s"),
    ("Tw",       "w-point time, the time between the pulse onset and w-point", "s"),
    ("Ta",       "a-point time, the time between the pulse onset and a-point", "s"),
    ("Tb",       "b-point time, the time between the pulse onset and b-point", "s"),
    ("Tc",       "c-point time, the time between the pulse onset and c-point", "s"),
    ("Td",       "d-point time, the time between the pulse onset and d-point", "s"),
    ("Te",       "e-point time, the time between the pulse onset and e-point", "s"),
    ("Tf",       "f-point time, the time between the pulse onset and f-point", "s"),
    ("Tb-c",     "b-c time, the time between the b-point and c-point", "s"),
    ("Tb-d",     "b-d time, the time between the b-point and d-point", "s"),
    ("Tp1",      "p1-point time, the time between the pulse onset and p1-point", "s"),
    ("Tp2",      "p2-point time, the time between the pulse onset and p2-point", "s"),
    ("Tp1-dp",   "p1-dia time, the time between the p1-point and diastolic peak", "s"),
    ("Tp2-dp",   "p2-dia time, the time between the p2-point and diastolic peak", "s"),
]

DERIV_RATIO_DEFS: list[tuple[str, str, str]] = [
    ("Tu/Tpi",       "Ratio of the u-point time vs. the pulse interval", "%"),
    ("Tv/Tpi",       "Ratio of the v-point time vs. the pulse interval", "%"),
    ("Tw/Tpi",       "Ratio of the w-point time vs. the pulse interval", "%"),
    ("Ta/Tpi",       "Ratio of the a-point time vs. the pulse interval", "%"),
    ("Tb/Tpi",       "Ratio of the b-point time vs. the pulse interval", "%"),
    ("Tc/Tpi",       "Ratio of the c-point time vs. the pulse interval", "%"),
    ("Td/Tpi",       "Ratio of the d-point time vs. the pulse interval", "%"),
    ("Te/Tpi",       "Ratio of the e-point time vs. the pulse interval", "%"),
    ("Tf/Tpi",       "Ratio of the f-point time vs. the pulse interval", "%"),
    ("(Tu-Ta)/Tpi",  "Ratio of the difference between u-point and a-point time vs. pulse interval", "%"),
    ("(Tv-Tb)/Tpi",  "Ratio of the difference between v-point and b-point time vs. pulse interval", "%"),
    ("Au/Asp",       "Ratio of the u-point amplitude vs. the systolic peak amplitude", "%"),
    ("Av/Au",        "Ratio of the v-point amplitude vs. the u-point amplitude", "%"),
    ("Aw/Au",        "Ratio of the w-point amplitude vs. the u-point amplitude", "%"),
    ("Ab/Aa",        "Ratio of the b-point amplitude vs. the a-point amplitude", "%"),
    ("Ac/Aa",        "Ratio of the c-point amplitude vs. the a-point amplitude", "%"),
    ("Ad/Aa",        "Ratio of the d-point amplitude vs. the a-point amplitude", "%"),
    ("Ae/Aa",        "Ratio of the e-point amplitude vs. the a-point amplitude", "%"),
    ("Af/Aa",        "Ratio of the f-point amplitude vs. the a-point amplitude", "%"),
    ("Ap2/Ap1",      "Ratio of the p2-point amplitude vs. the p1-point amplitude", "%"),
    ("(Ac-Ab)/Aa",   "Ratio of (c-point - b-point) amplitude vs. a-point amplitude", "%"),
    ("(Ad-Ab)/Aa",   "Ratio of (d-point - b-point) amplitude vs. a-point amplitude", "%"),
    ("AGI",          "Aging Index, (Ab-Ac-Ad-Ae)/Aa", "%"),
    ("AGImod",       "Modified aging index, (Ab-Ac-Ad)/Aa", "%"),
    ("AGIinf",       "Informal aging index, (Ab-Ae)/Aa", "%"),
    ("AI",           "Augmentation index, (PPG(Tp2)-PPG(Tp1))/Asp", "%"),
    ("RIp1",         "Reflection index of p1, Adp/(PPG(Tp1)-PPG(Tpi(0)))", "%"),
    ("RIp2",         "Reflection index of p2, Adp/(PPG(Tp2)-PPG(Tpi(0)))", "%"),
    ("SC",           "Spring constant, PPG''(Tsp)/((Asp-Au)/Asp)", "nu"),
    ("IPAD",         "Inflection point area plus normalised d-point amplitude", "nu"),
]


# ---------------------------------------------------------------------------
# Per-beat biomarker extractor
# ---------------------------------------------------------------------------

@dataclass
class _BeatContext:
    """Context for computing biomarkers of a single beat."""
    seg: np.ndarray          # PPG segment [onset:offset]
    seg_d1: np.ndarray       # 1st derivative segment
    seg_d2: np.ndarray       # 2nd derivative segment
    seg_d3: np.ndarray       # 3rd derivative segment
    peak_value: float
    peak_time: float
    next_peak_value: float
    next_peak_time: float
    onsets_values: np.ndarray  # [onset_value, offset_value]
    onsets_times: np.ndarray   # [onset_time, offset_time]
    fs: float
    fiducials: dict           # per-row fiducial points (sample positions)

    # Cached fiducial positions relative to onset
    dn: float = 0.0; dp: float = 0.0; Tdn: float = 0.0; Tdp: float = 0.0
    u: float = 0.0; v: float = 0.0; w: float = 0.0
    Tu: float = 0.0; Tv: float = 0.0; Tw: float = 0.0
    a: float = 0.0; b: float = 0.0; c: float = 0.0; d: float = 0.0; e: float = 0.0; f: float = 0.0
    Ta: float = 0.0; Tb: float = 0.0; Tc: float = 0.0; Td: float = 0.0; Te: float = 0.0; Tf: float = 0.0
    p1: float = 0.0; p2: float = 0.0; Tp1: float = 0.0; Tp2: float = 0.0

    def __post_init__(self):
        _fiducial_keys = ('dn', 'dp', 'u', 'v', 'w', 'a', 'b', 'c', 'd', 'e', 'f', 'p1', 'p2')
        for key in _fiducial_keys:
            setattr(self, key, float(self.fiducials.get(key, np.nan)))
            setattr(self, f'T{key}', getattr(self, key) / self.fs)

    # --- helpers ---
    def _find_nearest(self, arr, value) -> int:
        return int(np.abs(arr - value).argmin())

    def _sys_time_from_val(self, val) -> int:
        idx_peak = int(self.peak_time * self.fs) - int(self.onsets_times[0] * self.fs)
        vec = self.seg[:idx_peak]
        t_val = self._find_nearest(vec, val)
        return t_val + int(self.onsets_times[0] * self.fs)

    def _dia_time_from_val(self, val) -> int:
        idx_peak = int(self.peak_time * self.fs) - int(self.onsets_times[0] * self.fs)
        idx_right = int(self.onsets_times[1] * self.fs) - int(self.onsets_times[0] * self.fs)
        vec = self.seg[idx_peak:idx_right]
        t_val = self._find_nearest(vec, val)
        return t_val + int(self.peak_time * self.fs)

    def _baseline_slope(self) -> float:
        return (self.onsets_values[1] - self.onsets_values[0]) / (
            self.onsets_times[1] * self.fs - self.onsets_times[0] * self.fs)

    def _baseline_cst(self) -> float:
        return self.onsets_values[1] - self.onsets_values[0]

    # --- PPG signal biomarkers ---
    def get_Tpi(self) -> float: return self.onsets_times[1] - self.onsets_times[0]
    def get_Tpp(self) -> float: return self.next_peak_time - self.peak_time
    def get_Tsys(self) -> float: return self.Tdn
    def get_Tdia(self) -> float: return self.get_Tpi() - self.Tdp
    def get_Tsp(self) -> float: return self.peak_time - self.onsets_times[0]
    def get_Tdp(self) -> float: return self.Tdp
    def get_deltaT(self) -> float: return self.Tdp - self.get_Tsp()

    def get_Tsw_d(self, d_pct) -> float:
        val = (d_pct / 100) * (self.peak_value - self.onsets_values[0]) + self.onsets_values[0]
        t_d = self._sys_time_from_val(val)
        return self.peak_time - (t_d / self.fs)

    def get_Tdw_d(self, d_pct) -> float:
        val = (d_pct / 100) * (self.peak_value - self.onsets_values[1]) + self.onsets_values[1]
        t_d = self._dia_time_from_val(val)
        return (t_d / self.fs) - self.peak_time

    def get_Tpw_d(self, d_pct) -> float: return self.get_Tsw_d(d_pct) + self.get_Tdw_d(d_pct)
    def get_Tsw10(self) -> float: return self.get_Tsw_d(10)
    def get_Tsw25(self) -> float: return self.get_Tsw_d(25)
    def get_Tsw33(self) -> float: return self.get_Tsw_d(33)
    def get_Tsw50(self) -> float: return self.get_Tsw_d(50)
    def get_Tsw66(self) -> float: return self.get_Tsw_d(66)
    def get_Tsw75(self) -> float: return self.get_Tsw_d(75)
    def get_Tsw90(self) -> float: return self.get_Tsw_d(90)
    def get_Tdw10(self) -> float: return self.get_Tdw_d(10)
    def get_Tdw25(self) -> float: return self.get_Tdw_d(25)
    def get_Tdw33(self) -> float: return self.get_Tdw_d(33)
    def get_Tdw50(self) -> float: return self.get_Tdw_d(50)
    def get_Tdw66(self) -> float: return self.get_Tdw_d(66)
    def get_Tdw75(self) -> float: return self.get_Tdw_d(75)
    def get_Tdw90(self) -> float: return self.get_Tdw_d(90)
    def get_Tpw10(self) -> float: return self.get_Tpw_d(10)
    def get_Tpw25(self) -> float: return self.get_Tpw_d(25)
    def get_Tpw33(self) -> float: return self.get_Tpw_d(33)
    def get_Tpw50(self) -> float: return self.get_Tpw_d(50)
    def get_Tpw66(self) -> float: return self.get_Tpw_d(66)
    def get_Tpw75(self) -> float: return self.get_Tpw_d(75)
    def get_Tpw90(self) -> float: return self.get_Tpw_d(90)

    def get_Asp(self) -> float: return self.peak_value - self.onsets_values[0]
    def get_Adn(self) -> float: return self.seg[int(self.dn)] - self.onsets_values[0]
    def get_Adp(self) -> float: return self.seg[min(int(self.dp) + ADP_PAD_SAMPLES, len(self.seg) - 1)] - self.onsets_values[0]
    def get_Aoff(self) -> float: return self.onsets_values[1] - self.onsets_values[0]

    def get_AUCpi(self) -> float:
        left_t = int(self.onsets_times[0] * self.fs)
        right_t = int(self.onsets_times[1] * self.fs)
        slope = self._baseline_slope()
        cst = self._baseline_cst()
        baseline = slope * self.peak_time * self.fs + cst
        s = sum(self.seg[t] - slope * (t + left_t) + cst for t in range(len(self.seg)))
        denom = (self.peak_value - baseline) * (right_t - left_t)
        return AUC_SCALE * s / denom if denom != 0 else np.nan

    def get_AUCsys(self) -> float:
        left_t = int(self.onsets_times[0] * self.fs)
        right_t = int(self.onsets_times[1] * self.fs)
        slope = self._baseline_slope()
        cst = self._baseline_cst()
        baseline = slope * self.peak_time * self.fs + cst
        s = sum(self.seg[t] - slope * (t + left_t) + cst for t in range(min(int(self.dn), len(self.seg))))
        denom = (self.peak_value - baseline) * (right_t - left_t)
        return AUC_SCALE * s / denom if denom != 0 else np.nan
    def get_AUCdia(self) -> float: return self.get_AUCpi() - self.get_AUCsys()

    # --- Signal ratios ---
    def get_IPR(self) -> float: return 60 / self.get_Tpp() if self.get_Tpp() > 0 else np.nan
    def get_Tsys_Tdia(self) -> float: return self.get_Tsys() / self.get_Tdia() if self.get_Tdia() > 0 else np.nan
    def get_Tpwx_Tpi(self, d) -> float: return self.get_Tpw_d(d) / self.get_Tpi() if self.get_Tpi() > 0 else np.nan
    def get_Tpwx_Tsp(self, d) -> float: return self.get_Tpw_d(d) / self.get_Tsp() if self.get_Tsp() > 0 else np.nan
    def get_Tdwx_Tswx(self, d) -> float: return self.get_Tdw_d(d) / self.get_Tsw_d(d) if self.get_Tsw_d(d) > 0 else np.nan
    def get_Tsp_Tpi(self) -> float: return self.get_Tsp() / self.get_Tpi() if self.get_Tpi() > 0 else np.nan
    def get_Asp_Aoff(self) -> float: return self.get_Asp() / self.onsets_values[1] if self.onsets_values[1] != 0 else np.nan
    def get_Adp_Asp(self) -> float: return self.get_Adp() / self.get_Asp() if self.get_Asp() > 0 else np.nan
    def get_IPA(self) -> float: return self.get_AUCdia() / self.get_AUCsys() if self.get_AUCsys() > 0 else np.nan
    def get_Tsp_Asp(self) -> float: return self.get_Tsp() / self.get_Asp() if self.get_Asp() > 0 else np.nan
    def get_Asp_deltaT(self) -> float: return self.get_Asp() / (self.get_Tdp() - self.get_Tsp()) if (self.get_Tdp() - self.get_Tsp()) > 0 else np.nan
    def get_Asp_TpiTsp(self) -> float: return self.get_Asp() / (self.get_Tpi() - self.get_Tsp()) if (self.get_Tpi() - self.get_Tsp()) > 0 else np.nan

    def _ratio_Tpwx_Tpi(self, d) -> float: return self.get_Tpwx_Tpi(d)
    def _ratio_Tpwx_Tsp(self, d) -> float: return self.get_Tpwx_Tsp(d)
    def _ratio_Tdwx_Tswx(self, d) -> float: return self.get_Tdwx_Tswx(d)

    # --- Derivative biomarker accessors ---
    def get_Tu(self) -> float: return self.Tu
    def get_Tv(self) -> float: return self.Tv
    def get_Tw(self) -> float: return self.Tw
    def get_Ta(self) -> float: return self.Ta
    def get_Tb(self) -> float: return self.Tb
    def get_Tc(self) -> float: return self.Tc
    def get_Td(self) -> float: return self.Td
    def get_Te(self) -> float: return self.Te
    def get_Tf(self) -> float: return self.Tf
    def get_Tbc(self) -> float: return self.Tc - self.Tb
    def get_Tbd(self) -> float: return self.Td - self.Tb
    def get_Tp1(self) -> float: return self.Tp1
    def get_Tp2(self) -> float: return self.Tp2
    def get_Tp1_dp(self) -> float: return (self.dp - self.p1) / self.fs
    def get_Tp2_dp(self) -> float: return (self.dp - self.p2) / self.fs

    # --- Derivative ratios ---
    def _ratio_Tx_Tpi(self, Tx) -> float: return Tx / self.get_Tpp() if self.get_Tpp() > 0 else np.nan
    def get_Tu_Tpi(self) -> float: return self._ratio_Tx_Tpi(self.Tu)
    def get_Tv_Tpi(self) -> float: return self._ratio_Tx_Tpi(self.Tv)
    def get_Tw_Tpi(self) -> float: return self._ratio_Tx_Tpi(self.Tw)
    def get_Ta_Tpi(self) -> float: return self._ratio_Tx_Tpi(self.Ta)
    def get_Tb_Tpi(self) -> float: return self._ratio_Tx_Tpi(self.Tb)
    def get_Tc_Tpi(self) -> float: return self._ratio_Tx_Tpi(self.Tc)
    def get_Td_Tpi(self) -> float: return self._ratio_Tx_Tpi(self.Td)
    def get_Te_Tpi(self) -> float: return self._ratio_Tx_Tpi(self.Te)
    def get_Tf_Tpi(self) -> float: return self._ratio_Tx_Tpi(self.Tf)
    def get_TuTa_Tpi(self) -> float: return (self.Tu - self.Ta) / self.get_Tpi() if self.get_Tpi() > 0 else np.nan
    def get_TvTb_Tpi(self) -> float: return (self.Tv - self.Tb) / self.get_Tpi() if self.get_Tpi() > 0 else np.nan

    def _safe_div(self, a, b) -> float: return a / b if b != 0 else np.nan
    def get_Au_Asp(self) -> float:
        u_idx = int(self.u)
        return self._safe_div(self.seg_d1[min(u_idx, len(self.seg_d1) - 1)], self.peak_value)
    def get_Av_Au(self) -> float:
        u_idx, v_idx = int(self.u), int(self.v)
        return self._safe_div(self.seg_d1[min(v_idx, len(self.seg_d1) - 1)],
                              self.seg_d1[min(u_idx, len(self.seg_d1) - 1)])
    def get_Aw_Au(self) -> float:
        u_idx, w_idx = int(self.u), int(self.w)
        return self._safe_div(self.seg_d1[min(w_idx, len(self.seg_d1) - 1)],
                              self.seg_d1[min(u_idx, len(self.seg_d1) - 1)])
    def _ratio_Ax_Aa(self, x_idx) -> float:
        a_idx = int(self.a)
        return self._safe_div(self.seg_d2[min(int(x_idx), len(self.seg_d2) - 1)],
                              self.seg_d2[min(a_idx, len(self.seg_d2) - 1)])
    def get_Ab_Aa(self) -> float: return self._ratio_Ax_Aa(self.b)
    def get_Ac_Aa(self) -> float: return self._ratio_Ax_Aa(self.c)
    def get_Ad_Aa(self) -> float: return self._ratio_Ax_Aa(self.d)
    def get_Ae_Aa(self) -> float: return self._ratio_Ax_Aa(self.e)
    def get_Af_Aa(self) -> float: return self._ratio_Ax_Aa(self.f)
    def get_Ap2_Ap1(self) -> float:
        p1_idx, p2_idx = int(self.p1), int(self.p2)
        return self._safe_div(self.seg[min(p2_idx, len(self.seg) - 1)],
                              self.seg[min(p1_idx, len(self.seg) - 1)])
    def get_AcAb_Aa(self) -> float:
        a_idx, b_idx, c_idx = int(self.a), int(self.b), int(self.c)
        Aa = self.seg_d2[min(a_idx, len(self.seg_d2) - 1)]
        Ab = self.seg_d2[min(b_idx, len(self.seg_d2) - 1)]
        Ac = self.seg_d2[min(c_idx, len(self.seg_d2) - 1)]
        return self._safe_div(Ac - Ab, Aa)
    def get_AdAb_Aa(self) -> float:
        a_idx, b_idx, d_idx = int(self.a), int(self.b), int(self.d)
        Aa = self.seg_d2[min(a_idx, len(self.seg_d2) - 1)]
        Ab = self.seg_d2[min(b_idx, len(self.seg_d2) - 1)]
        Ad = self.seg_d2[min(d_idx, len(self.seg_d2) - 1)]
        return self._safe_div(Ad - Ab, Aa)
    def get_AGI(self) -> float:
        a_idx, b_idx, c_idx, d_idx, e_idx = int(self.a), int(self.b), int(self.c), int(self.d), int(self.e)
        Aa = self.seg_d2[min(a_idx, len(self.seg_d2) - 1)]
        Ab = self.seg_d2[min(b_idx, len(self.seg_d2) - 1)]
        Ac = self.seg_d2[min(c_idx, len(self.seg_d2) - 1)]
        Ad = self.seg_d2[min(d_idx, len(self.seg_d2) - 1)]
        Ae = self.seg_d2[min(e_idx, len(self.seg_d2) - 1)]
        return self._safe_div(Ab - Ac - Ad - Ae, Aa)
    def get_AGImod(self) -> float:
        a_idx, b_idx, c_idx, d_idx = int(self.a), int(self.b), int(self.c), int(self.d)
        Aa = self.seg_d2[min(a_idx, len(self.seg_d2) - 1)]
        Ab = self.seg_d2[min(b_idx, len(self.seg_d2) - 1)]
        Ac = self.seg_d2[min(c_idx, len(self.seg_d2) - 1)]
        Ad = self.seg_d2[min(d_idx, len(self.seg_d2) - 1)]
        return self._safe_div(Ab - Ac - Ad, Aa)
    def get_AGIinf(self) -> float:
        a_idx, b_idx, e_idx = int(self.a), int(self.b), int(self.e)
        Aa = self.seg_d2[min(a_idx, len(self.seg_d2) - 1)]
        Ab = self.seg_d2[min(b_idx, len(self.seg_d2) - 1)]
        Ae = self.seg_d2[min(e_idx, len(self.seg_d2) - 1)]
        return self._safe_div(Ab - Ae, Aa)
    def get_AI(self) -> float:
        p1_idx, p2_idx = int(self.p1), int(self.p2)
        return self._safe_div(self.seg[min(p2_idx, len(self.seg) - 1)] - self.seg[min(p1_idx, len(self.seg) - 1)], self.peak_value)
    def get_RIp1(self) -> float:
        p1_idx = int(self.p1)
        return self._safe_div(self.get_Adp(), self.seg[min(p1_idx, len(self.seg) - 1)])
    def get_RIp2(self) -> float:
        p2_idx = int(self.p2)
        return self._safe_div(self.get_Adp(), self.seg[min(p2_idx, len(self.seg) - 1)])
    def get_SC(self) -> float:
        tsp_sample = int(self.get_Tsp() * self.fs)
        ddx_sp = self.seg_d2[min(tsp_sample, len(self.seg_d2) - 1)]
        SPA = self.get_Asp()
        MS = self.seg[min(int(self.u), len(self.seg) - 1)]
        return self._safe_div(ddx_sp, self._safe_div(SPA - MS, SPA))
    def get_IPAD(self) -> float: return self.get_IPA() + self.get_Ad_Aa()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Map biomarker names -> method names on _BeatContext.
# Parametric dispatch uses (method_name, pct) tuples instead of setattr injection.
_BM_FUNC_MAP = {
    # PPG signal
    "Tpi": "get_Tpi", "Tpp": "get_Tpp", "Tsys": "get_Tsys", "Tdia": "get_Tdia",
    "Tsp": "get_Tsp", "Tdp": "get_Tdp", "deltaT": "get_deltaT",
    "Tsw10": "get_Tsw10", "Tsw25": "get_Tsw25", "Tsw33": "get_Tsw33",
    "Tsw50": "get_Tsw50", "Tsw66": "get_Tsw66", "Tsw75": "get_Tsw75", "Tsw90": "get_Tsw90",
    "Tdw10": "get_Tdw10", "Tdw25": "get_Tdw25", "Tdw33": "get_Tdw33",
    "Tdw50": "get_Tdw50", "Tdw66": "get_Tdw66", "Tdw75": "get_Tdw75", "Tdw90": "get_Tdw90",
    "Tpw10": "get_Tpw10", "Tpw25": "get_Tpw25", "Tpw33": "get_Tpw33",
    "Tpw50": "get_Tpw50", "Tpw66": "get_Tpw66", "Tpw75": "get_Tpw75", "Tpw90": "get_Tpw90",
    "Asp": "get_Asp", "Adn": "get_Adn", "Adp": "get_Adp", "Aoff": "get_Aoff",
    "AUCpi": "get_AUCpi", "AUCsys": "get_AUCsys", "AUCdia": "get_AUCdia",
    # Signal ratios (parametric dispatch uses (method_name, pct) tuples)
    "IPR": "get_IPR", "Tsys/Tdia": "get_Tsys_Tdia",
    "Tpw25/Tpi": ("_ratio_Tpwx_Tpi", 25), "Tpw50/Tpi": ("_ratio_Tpwx_Tpi", 50), "Tpw75/Tpi": ("_ratio_Tpwx_Tpi", 75),
    "Tpw25/Tsp": ("_ratio_Tpwx_Tsp", 25), "Tpw50/Tsp": ("_ratio_Tpwx_Tsp", 50), "Tpw75/Tsp": ("_ratio_Tpwx_Tsp", 75),
    "Tdw10/Tsw10": ("_ratio_Tdwx_Tswx", 10), "Tdw25/Tsw25": ("_ratio_Tdwx_Tswx", 25),
    "Tdw33/Tsw33": ("_ratio_Tdwx_Tswx", 33), "Tdw50/Tsw50": ("_ratio_Tdwx_Tswx", 50),
    "Tdw66/Tsw66": ("_ratio_Tdwx_Tswx", 66), "Tdw75/Tsw75": ("_ratio_Tdwx_Tswx", 75),
    "Tdw90/Tsw90": ("_ratio_Tdwx_Tswx", 90),
    "Tsp/Tpi": "get_Tsp_Tpi", "Asp/Aoff": "get_Asp_Aoff", "Adp/Asp": "get_Adp_Asp",
    "IPA": "get_IPA", "Tsp/Asp": "get_Tsp_Asp", "Asp/deltaT": "get_Asp_deltaT",
    "Asp/(Tpi-Tsp)": "get_Asp_TpiTsp",
    # PPG derivatives
    "Tu": "get_Tu", "Tv": "get_Tv", "Tw": "get_Tw",
    "Ta": "get_Ta", "Tb": "get_Tb", "Tc": "get_Tc", "Td": "get_Td", "Te": "get_Te", "Tf": "get_Tf",
    "Tb-c": "get_Tbc", "Tb-d": "get_Tbd", "Tp1": "get_Tp1", "Tp2": "get_Tp2",
    "Tp1-dp": "get_Tp1_dp", "Tp2-dp": "get_Tp2_dp",
    # Derivatives ratios
    "Tu/Tpi": "get_Tu_Tpi", "Tv/Tpi": "get_Tv_Tpi", "Tw/Tpi": "get_Tw_Tpi",
    "Ta/Tpi": "get_Ta_Tpi", "Tb/Tpi": "get_Tb_Tpi", "Tc/Tpi": "get_Tc_Tpi",
    "Td/Tpi": "get_Td_Tpi", "Te/Tpi": "get_Te_Tpi", "Tf/Tpi": "get_Tf_Tpi",
    "(Tu-Ta)/Tpi": "get_TuTa_Tpi", "(Tv-Tb)/Tpi": "get_TvTb_Tpi",
    "Au/Asp": "get_Au_Asp", "Av/Au": "get_Av_Au", "Aw/Au": "get_Aw_Au",
    "Ab/Aa": "get_Ab_Aa", "Ac/Aa": "get_Ac_Aa", "Ad/Aa": "get_Ad_Aa",
    "Ae/Aa": "get_Ae_Aa", "Af/Aa": "get_Af_Aa", "Ap2/Ap1": "get_Ap2_Ap1",
    "(Ac-Ab)/Aa": "get_AcAb_Aa", "(Ad-Ab)/Aa": "get_AdAb_Aa",
    "AGI": "get_AGI", "AGImod": "get_AGImod", "AGIinf": "get_AGIinf",
    "AI": "get_AI", "RIp1": "get_RIp1", "RIp2": "get_RIp2",
    "SC": "get_SC", "IPAD": "get_IPAD",
}


def extract_biomarkers(
    filt_sig: np.ndarray,
    filt_d1: np.ndarray,
    filt_d2: np.ndarray,
    filt_d3: np.ndarray,
    fs: float,
    peaks: np.ndarray,
    onsets: np.ndarray,
    fiducials: dict[str, np.ndarray],
) -> tuple[dict, dict, dict]:
    """Extract all 74 PPG biomarkers across all heartbeats.

    Args:
        filt_sig: Filtered PPG signal.
        filt_d1..filt_d3: 1st, 2nd, 3rd derivatives.
        fs: Sampling frequency.
        peaks: Systolic peak indices.
        onsets: Pulse onset indices.
        fiducials: Dict of fiducial point arrays (from extract_fiducials).

    Returns:
        (bm_defs, bm_vals, bm_stats): Biomarker definitions, per-beat values,
        and summary statistics.
    """
    # Definitions
    defs = {
        'ppg_sig': PPG_SIGNAL_DEFS,
        'sig_ratios': SIGNAL_RATIO_DEFS,
        'ppg_derivs': PPG_DERIV_DEFS,
        'derivs_ratios': DERIV_RATIO_DEFS,
    }

    # Build name lists per category
    cat_names = {
        'ppg_sig': [d[0] for d in PPG_SIGNAL_DEFS],
        'sig_ratios': [d[0] for d in SIGNAL_RATIO_DEFS],
        'ppg_derivs': [d[0] for d in PPG_DERIV_DEFS],
        'derivs_ratios': [d[0] for d in DERIV_RATIO_DEFS],
    }

    # Collect per-beat values
    all_names = [n for names in cat_names.values() for n in names]
    bm_values = {bm: [] for bm in all_names}

    n_fp = min(len(onsets) - 1, len(fiducials.get('on', [])) - 1)

    for i in range(n_fp):
        onset = int(onsets[i])
        offset = int(onsets[i + 1])
        if offset <= onset or offset > len(filt_sig):
            continue

        # Find peak in this beat
        beat_mask = (peaks > onset) & (peaks < offset)
        beat_peaks = peaks[beat_mask]
        if len(beat_peaks) != 1:
            continue
        peak = int(beat_peaks[0])

        peak_value = float(filt_sig[peak])
        onset_value = float(filt_sig[onset])
        if peak_value - onset_value == 0:
            continue

        offset_value = float(filt_sig[offset])
        idx = int(np.where(peaks == peak)[0][0])

        if idx + 1 >= len(peaks):
            continue

        next_peak_value = float(filt_sig[int(peaks[idx + 1])])
        next_peak_time = float(peaks[idx + 1]) / fs

        # Build per-row fiducials dict
        fp_row = {}
        for key in fiducials:
            if i < len(fiducials[key]):
                fp_row[key] = fiducials[key][i]

        try:
            ctx = _BeatContext(
                seg=filt_sig[onset:offset],
                seg_d1=filt_d1[onset:offset],
                seg_d2=filt_d2[onset:offset],
                seg_d3=filt_d3[onset:offset],
                peak_value=peak_value,
                peak_time=peak / fs,
                next_peak_value=next_peak_value,
                next_peak_time=next_peak_time,
                onsets_values=np.array([onset_value, offset_value]),
                onsets_times=np.array([onset / fs, offset / fs]),
                fs=fs,
                fiducials=fp_row,
            )
            for bm_name in all_names:
                method_ref = _BM_FUNC_MAP.get(bm_name)
                if method_ref is not None:
                    try:
                        if isinstance(method_ref, tuple):
                            method_name, param = method_ref
                            bm_values[bm_name].append(getattr(ctx, method_name)(param))
                        else:
                            bm_values[bm_name].append(getattr(ctx, method_ref)())
                    except (IndexError, ValueError, ZeroDivisionError):
                        bm_values[bm_name].append(np.nan)
                else:
                    bm_values[bm_name].append(np.nan)
        except (IndexError, ValueError):
            continue

    # Split into categories
    vals = {}
    for cat, names in cat_names.items():
        vals[cat] = {name: np.array(bm_values[name]) for name in names}

    # Statistics
    stats = _compute_statistics(vals)

    return defs, vals, stats


def _compute_statistics(bm_vals: dict) -> dict:
    """Compute summary statistics for each biomarker category."""
    result = {}
    for cat, cat_vals in bm_vals.items():
        cat_stats = {}
        for name, data in cat_vals.items():
            d = data[~np.isnan(data)]
            if len(d) < 3:
                continue
            cat_stats[name] = {
                'mean': float(np.mean(d)),
                'median': float(np.median(d)),
                'std': float(np.std(d)),
                'percentile_25': float(np.percentile(d, 25)),
                'percentile_75': float(np.percentile(d, 75)),
                'iqr': float(np.percentile(d, 75) - np.percentile(d, 25)),
                'skew': float(sp_stats.skew(d)),
                'kurtosis': float(sp_stats.kurtosis(d)),
                'mad': float(np.mean(np.abs(d - np.mean(d)))),
            }
        result[cat] = cat_stats
    return result
