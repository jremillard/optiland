"""Checks that a lens can be made as it is drawn."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from optiland.geometries import Plane, StandardGeometry
from optiland.iso10110._geometry import _sag_curve, _surf_z

if TYPE_CHECKING:
    from optiland.iso10110._geometry import _Geo

#: Thickness in mm below which two surfaces cross, and don't just meet.
_CROSSING = -1e-6

#: Rise of the slope outside the clear aperture that counts as running away.
_RUNAWAY_SLOPE = 1.0


def drawing_problems(geo: _Geo) -> list[str]:
    """Return a sentence for each reason the drawn lens cannot be right.

    Args:
        geo: The fitted element.
    """
    return [*_too_narrow(geo), *_crossing(geo), *_running_away(geo)]


def _too_narrow(geo: _Geo) -> list[str]:
    """Report surfaces that need more than the diameter of the element."""
    problems = []
    for index, needed in zip(geo.element.surface_indices, geo.needed, strict=True):
        stated = geo.spec.get_surface_spec(index).ca_diameter
        size = 2.0 * needed if stated is None else stated
        if size > 2.0 * geo.sa_max + 1e-6:
            problems.append(
                f"surface {index} needs a clear aperture of {size:.2f} mm, more than "
                f"the element diameter of {2.0 * geo.sa_max:.2f} mm."
            )
    return problems


def _crossing(geo: _Geo) -> list[str]:
    """Report neighbouring surfaces that cross inside the drawn diameter."""
    surfaces, indices = geo.element.surfaces, geo.element.surface_indices
    vertices = [_surf_z(surface) for surface in surfaces]
    direction = np.sign(vertices[-1] - vertices[0])
    z = np.array([_sag_curve(surface, geo.sa_max)[:, 0] for surface in surfaces])
    gaps = np.min(np.diff(z, axis=0) * direction, axis=1)
    return [
        f"surfaces {indices[i]} and {indices[i + 1]} cross inside the drawn diameter "
        f"of {2.0 * geo.sa_max:.2f} mm, so the lens cannot be made as drawn. Set "
        "surface apertures or the element diameter."
        for i in np.flatnonzero(gaps < _CROSSING)
    ]


def _running_away(geo: _Geo) -> list[str]:
    """Report aspheres whose shape is meaningless out to the drawn diameter.

    A polynomial is only designed for the clear aperture and may turn sharply
    outside it. Planes, spheres and conics are safe to continue.
    """
    problems = []
    for index, surface, sa in zip(
        geo.element.surface_indices, geo.element.surfaces, geo.sa, strict=True
    ):
        if type(surface.geometry) in (Plane, StandardGeometry):
            continue
        profile = _sag_curve(surface, geo.sa_max)
        slope = np.abs(np.gradient(profile[:, 0], profile[:, 1]))
        inside = np.abs(profile[:, 1]) <= sa
        if inside.all() or not inside.any():
            continue
        if slope[~inside].max() > slope[inside].max() + _RUNAWAY_SLOPE:
            problems.append(
                f"surface {index} turns sharply between its clear aperture of "
                f"{2.0 * sa:.2f} mm and the drawn diameter of "
                f"{2.0 * geo.sa_max:.2f} mm, so its edge is not reliable."
            )
    return problems
