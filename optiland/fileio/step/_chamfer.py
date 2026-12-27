"""Protective chamfers between the end faces and the cylinder of a lens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq

from optiland.fileio.step._profile import sag_at

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from optiland.surfaces.standard_surface import Surface

# ISO 10110-11 Table 1: largest lens diameter, then the range of the width, all in
# mm. The last row is also used for larger lenses.
_WIDTHS = ((10.0, 0.1, 0.3), (30.0, 0.3, 0.5), (100.0, 0.3, 0.8), (300.0, 0.8, 1.6))


@dataclass(frozen=True)
class Chamfer:
    """A conical chamfer.

    Attributes:
        radius: Radius at which it meets the end face.
        face: z at that radius, from the vertex of the surface.
        side: z at which it meets the cylinder, from the vertex of the surface.
        slope: Change of z per radius between the two.
    """

    radius: float
    face: float
    side: float
    slope: float


def default_chamfer_width(diameter: float) -> float:
    """Return the middle of the ISO 10110-11 range for a lens of *diameter* mm."""
    fitting = (row for row in _WIDTHS if diameter <= row[0])
    _, low, high = next(fitting, _WIDTHS[-1])
    return (low + high) / 2.0


def outline(
    surface: Surface,
    edge: float,
    r: NDArray[np.floating],
    chamfer: Chamfer | None = None,
) -> NDArray[np.floating]:
    """Return z of an end face from its vertex, at the radii *r*.

    The face is the optical surface up to *edge*, then a flat ring, then the chamfer.
    """
    z = sag_at(surface.geometry, np.minimum(r, edge))
    if chamfer is None:
        return z
    cone = chamfer.face + chamfer.slope * (r - chamfer.radius)
    return np.where(r > chamfer.radius, cone, z)


def fit_chamfer(
    surface: Surface, edge: float, rim: float, inward: float, width: float
) -> Chamfer | None:
    """Return the chamfer that is equally inclined to the end face and the cylinder.

    It takes the same length off both, measured from the sharp corner. *width* is
    the distance between the two edges it leaves.

    Args:
        surface: The optical surface.
        edge: Semi-diameter up to which the surface keeps its optical shape.
        rim: Mechanical semi-diameter.
        inward: 1 if the glass is on the +z side of the surface, -1 if not.
        width: Width across the face of the chamfer, in mm.

    Returns:
        The chamfer, or None if it would take away half of the semi-diameter.
    """

    def height(r: float) -> float:
        return float(outline(surface, edge, np.array([r]))[0])

    corner = height(rim)

    def chamfer_from(radius: float) -> Chamfer:
        face = height(radius)
        leg = float(np.hypot(rim - radius, face - corner))
        side = corner + inward * leg
        return Chamfer(radius, face, side, (side - face) / (rim - radius))

    def excess(radius: float) -> float:
        if radius == rim:
            return -width
        chamfer = chamfer_from(radius)
        return float(np.hypot(rim - radius, chamfer.side - chamfer.face)) - width

    if excess(rim / 2.0) <= 0:
        return None
    return chamfer_from(brentq(excess, rim / 2.0, rim, xtol=1e-13, rtol=1e-14))
