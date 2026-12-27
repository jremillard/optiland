"""Interferogram analysis: measured phase maps of surfaces and wavefronts.

Reads a phase map from a Zygo file or computes it from phase-shifted frames,
unwraps it, and gives its error, its Zernike coefficients and a geometry with the
measured form error. The maps are measured data, so this package works on NumPy
arrays with either backend.
"""

from __future__ import annotations

from .interferogram import Interferogram
from .phase_shifting import phase_from_frames
from .unwrapping import unwrap_phase
from .zygo import ZygoData, read_zygo_dat

__all__ = [
    "Interferogram",
    "ZygoData",
    "phase_from_frames",
    "read_zygo_dat",
    "unwrap_phase",
]
