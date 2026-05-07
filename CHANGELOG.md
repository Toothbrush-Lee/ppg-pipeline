# Changelog

## 0.1.0 (2026-05-06)

Initial standalone release extracted from the SensorOriginalData project.

### Features
- Beat detection via Aboy et al. (2005) algorithm
- 15 fiducial point types: systolic peak, onset, dicrotic notch, diastolic peak,
  1st/2nd/3rd derivative landmarks (u, v, w, a, b, c, d, e, f, p1, p2)
- 102 morphological biomarkers across 4 categories (signal, ratios, derivatives, derivative ratios)
- Per-beat Signal Quality Index (SQI) via template correlation
- HRV metrics: SDNN, RMSSD, PNN50, instantaneous HR
- Full type hints and comprehensive documentation
