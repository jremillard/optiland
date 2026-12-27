"""Lens design: ranked starting points, and requirements a lens can be judged by.

:func:`starting_points` generates lenses with the optional ``protolens``
package (``pip install "optiland[design]"``). It validates the request, calls
protolens lazily and wraps the answer in Optiland objects. :class:`LensSpec`
states what a lens must achieve and judges any lens against it, and
:func:`diagnose` explains why a lens misses it. Neither needs protolens.
Importing this subpackage never imports protolens.
"""

from __future__ import annotations

from optiland.design._as_built import AsBuiltReport, as_built
from optiland.design._diagnose import diagnose
from optiland.design._diagnosis import (
    Diagnosis,
    ErrorPart,
    ImageError,
    SurfaceStrain,
)
from optiland.design._explore import (
    Candidate,
    Exploration,
    ExploreOptions,
    ExploreProgress,
    explore,
)
from optiland.design._levers import OptimizerRun, Trial
from optiland.design._metrics import (
    REQUIRED,
    Metric,
    MetricRegistry,
    Sample,
    metric_registry,
)
from optiland.design._operands import OperandSpec
from optiland.design._report import RequirementResult, SpecReport, Status
from optiland.design._results import StartingPoint, StartingPointError, StartingPoints
from optiland.design._spec import LensSpec, Requirement
from optiland.design._starting_points import starting_points

__all__ = [
    "REQUIRED",
    "AsBuiltReport",
    "Candidate",
    "Diagnosis",
    "ErrorPart",
    "Exploration",
    "ExploreOptions",
    "ExploreProgress",
    "ImageError",
    "LensSpec",
    "Metric",
    "MetricRegistry",
    "OperandSpec",
    "OptimizerRun",
    "Requirement",
    "RequirementResult",
    "Sample",
    "SpecReport",
    "StartingPoint",
    "StartingPointError",
    "StartingPoints",
    "Status",
    "SurfaceStrain",
    "Trial",
    "as_built",
    "diagnose",
    "explore",
    "metric_registry",
    "starting_points",
]
