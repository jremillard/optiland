"""Size of the light beam on each surface, from traced rays."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from optiland.optic.optic import Optic
    from optiland.surfaces.standard_surface import Surface


def surface_placement(
    surface: Surface,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Return the global position and rotation matrix of a surface."""
    position, rotation = surface.geometry.cs.get_effective_transform()
    return (
        np.asarray(be.to_numpy(position), dtype=float).reshape(3),
        np.asarray(be.to_numpy(rotation), dtype=float).reshape(3, 3),
    )


def beam_semi_diameters(optic: Optic) -> NDArray[np.floating]:
    """Return the height of the outermost ray on each surface over all fields.

    Real rays are traced because paraxial heights are far off in wide-angle lenses.
    Without a field type, only the on-axis beam is known.
    """
    # Tracing records the rays on the surfaces, where the caller's own may be
    optic = copy.deepcopy(optic)
    fields = optic.fields.get_field_coords()
    if optic.fields.field_definition is None:
        optic.fields.set_type("angle")
        fields = [(0.0, 0.0)]
    placements = [surface_placement(surface) for surface in optic.surfaces]
    size = np.zeros(len(placements))
    for field in fields:
        for wavelength in optic.wavelengths.get_wavelengths():
            optic.trace(*field, wavelength, num_rays=6, distribution="hexapolar")
            recorded = (optic.surfaces.x, optic.surfaces.y, optic.surfaces.z)
            points = np.stack([be.to_numpy(v) for v in recorded], axis=-1)
            reached = be.to_numpy(optic.surfaces.intensity) > 0
            for i, (position, rotation) in enumerate(placements):
                if not np.isfinite(position).all():
                    continue  # an object at infinity
                hits = points[i][reached[i]]
                local = (hits[np.isfinite(hits).all(axis=1)] - position) @ rotation
                if len(local):
                    size[i] = max(size[i], np.max(np.hypot(local[:, 0], local[:, 1])))
    return size
