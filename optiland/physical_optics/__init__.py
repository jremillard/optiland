"""Scalar physical-optics field models and propagation algorithms."""

from __future__ import annotations

from .diagnostics import (
    BoundaryDiagnostic,
    WraparoundDiagnostic,
    boundary_diagnostic,
    wraparound_diagnostic,
)
from .field import ScalarField, gaussian_field
from .gaussian_beam import GaussianBeam
from .propagation import angular_spectrum, fresnel_transform
from .system import SystemPropagation, propagate_through_system

__all__ = [
    "BoundaryDiagnostic",
    "GaussianBeam",
    "ScalarField",
    "SystemPropagation",
    "WraparoundDiagnostic",
    "angular_spectrum",
    "boundary_diagnostic",
    "fresnel_transform",
    "gaussian_field",
    "propagate_through_system",
    "wraparound_diagnostic",
]
