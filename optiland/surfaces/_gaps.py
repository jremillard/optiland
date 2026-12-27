"""Stored thicknesses and the gaps between the surface vertices.

A surface stores the thickness behind it, and some edits rebuild the vertex
positions from these stored values. The stored value is not the real gap when the
next surface was placed by an absolute ``z`` or was moved directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.paraxial_path import require_global_z_geometry

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland.surfaces.standard_surface import Surface


def sync_thicknesses(surfaces: Sequence[Surface], start_index: int = 1) -> None:
    """Bring stored thicknesses in step with the vertex positions.

    Call this before positions are rebuilt from the thicknesses, so that the
    rebuild keeps every gap. A thickness that matches its gap within rounding is
    left as it is, which keeps its autograd history. The beam path must run along
    global z.

    Args:
        surfaces: All surfaces of the system, in order.
        start_index: The first surface whose thickness is checked. Defaults to 1,
            the first surface after the object.
    """
    eps = be.finfo(be.to_numpy(be.array(0.0)).dtype).eps
    checked = list(surfaces)[start_index:]
    z = [float(be.to_numpy(s.geometry.cs.z).reshape(-1)[0]) for s in checked]
    for k, surface in enumerate(checked[:-1]):
        gap = z[k + 1] - z[k]
        stored = float(be.to_numpy(surface.thickness).reshape(-1)[0])
        if abs(gap - stored) > 16 * eps * max(abs(z[k]), abs(z[k + 1])):
            surface.thickness = gap


def prepare_rebuild(
    surfaces: Sequence[Surface], new_chain: Sequence[Surface], operation: str
) -> None:
    """Check an edit that rebuilds positions, then sync the stored thicknesses.

    Args:
        surfaces: The surfaces before the edit.
        new_chain: The surfaces as they will be after the edit.
        operation: Human-readable name of the edit, for the error message.

    Raises:
        UnsupportedParaxialGeometryError: If the beam path of ``new_chain`` does
            not run along global z. Nothing is changed in that case.
    """
    require_global_z_geometry(new_chain, operation)
    sync_thicknesses(surfaces)
