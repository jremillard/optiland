"""The thickness behind a surface, for code that reports it.

``Surface.thickness`` holds the value that the surface was added with. It stays 0
if the next surface was placed by an absolute ``z``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import optiland.backend as be

if TYPE_CHECKING:
    from optiland._types import ScalarOrArray
    from optiland.surfaces.surface_group import SurfaceGroup


def current_thickness(surfaces: SurfaceGroup, index: int) -> ScalarOrArray:
    """Thickness behind a surface, whichever way the lens was entered.

    A stored thickness other than 0 is returned as it is. Otherwise the thickness
    is the gap between the vertices, which has the sign that a thickness has
    after mirrors, also in a folded system.

    Args:
        surfaces: The surfaces of the lens.
        index: The index of the surface in front of the gap.

    Returns:
        The thickness. 0 for the last surface, unless one was stored.
    """
    stored = surfaces[index].thickness
    if stored != 0 or index + 1 >= len(surfaces):
        return stored
    gap = float(be.to_numpy(surfaces.get_thickness(index)).reshape(-1)[0])
    # Two vertices at infinity have no gap between them.
    return stored if math.isnan(gap) else gap
