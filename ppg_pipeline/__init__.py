# SPDX-License-Identifier: MIT
"""Modern PPG Signal Processing Pipeline.

Refactored from pyPPG (https://github.com/MartonGA/pyPPG) with:
- Clean dataclass-based signal representation (no DotMap + exec)
- NumPy 2.0+ compatibility
- Proper type hints
- Modular design

Reference: Aboy M et al., IEEE Trans Biomed Eng 2005; 52: 1662-70.
"""

from ppg_pipeline.pipeline import (
    PPGSignal,
    FiducialPoints,
    Biomarkers,
    PPGResult,
    process_ppg,
)
from ppg_pipeline.beat_detection import BeatDetectorConfig
from ppg_pipeline.preprocessing import preprocess_ppg
from ppg_pipeline.quality import get_ppg_sqi

__all__ = [
    "PPGSignal",
    "FiducialPoints",
    "Biomarkers",
    "PPGResult",
    "BeatDetectorConfig",
    "process_ppg",
    "preprocess_ppg",
    "get_ppg_sqi",
]
