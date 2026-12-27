"""Reference geometry for the design of a mount: stop, image and clear apertures."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from optiland.fileio.step._bodies import IMAGE_NAME, STOP_NAME, Face
from optiland.fileio.step._profile import (
    PlaneProfile,
    build_profile,
    is_rotationally_symmetric,
    sag_at,
)
from optiland.iso10110._beam import beam_semi_diameters, surface_placement
from optiland.iso10110.elements import identify_elements

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from optiland.optic import Optic

# A beam smaller than this (mm) is a point, which cannot be drawn as a sheet.
_POINT = 1e-6


@dataclass(frozen=True)
class Sheet:
    """A surface without thickness, as wide as the beam.

    Attributes:
        name: Name of the part.
        face: Shape of the sheet, in its own frame.
        position: Origin of that frame in the global frame.
        rotation: Rotation matrix from that frame to the global frame.
    """

    name: str
    face: Face
    position: NDArray[np.floating]
    rotation: NDArray[np.floating]


@dataclass(frozen=True)
class Circle:
    """The edge of the beam on a lens surface, in the global frame.

    Attributes:
        name: Name of the surface, such as ``surface_3``.
        radius: Height of the outermost ray.
        center: Center of the circle.
        rotation: Rotation matrix from the frame of the surface to the global frame.
    """

    name: str
    radius: float
    center: NDArray[np.floating]
    rotation: NDArray[np.floating]


@dataclass(frozen=True)
class ReferenceGeometry:
    """Everything in the file that is not glass.

    Attributes:
        sheets: The stop and the image, where rays reach them.
        clear_apertures: One circle for each outer surface of the lenses.
    """

    sheets: list[Sheet]
    clear_apertures: list[Circle]


def _sheet(optic: Optic, name: str, index: int, radius: float) -> Sheet | None:
    """Return the part of a surface that the beam uses, or None if there is none."""
    surface = optic.surfaces[index]
    position, rotation = surface_placement(surface)
    if not np.isfinite(position).all() or radius < _POINT:
        warnings.warn(
            f"The beam has no size on surface {index}, so the {name} is not in the "
            "STEP model.",
            stacklevel=4,
        )
        return None
    if is_rotationally_symmetric(surface.geometry, radius):
        profile = build_profile(surface.geometry, radius)
        rim = float(sag_at(surface.geometry, np.array([radius]))[0])
    else:
        profile, rim = PlaneProfile(), 0.0
    face = Face(
        profile=profile,
        vertex=0.0,
        edge=radius,
        rim=rim,
        ring=radius,
        side=rim,
        name=f"surface_{index}",
    )
    return Sheet(name, face, position, rotation)


def build_reference_geometry(
    optic: Optic, elements: Sequence[int] | None
) -> ReferenceGeometry:
    """Return the stop, the image and the clear apertures, sized by traced rays.

    Args:
        optic: The optic.
        elements: Zero-based lens elements to include, or None for all.
    """
    beam = beam_semi_diameters(optic)
    image = len(beam) - 1
    places = ((STOP_NAME, optic.surfaces.stop_index), (IMAGE_NAME, image))
    sheets = [_sheet(optic, name, index, float(beam[index])) for name, index in places]
    found = identify_elements(optic)
    circles = []
    for element in found if elements is None else [found[i] for i in elements]:
        for index in (element.surface_indices[0], element.surface_indices[-1]):
            radius = float(beam[index])
            if radius < _POINT:
                continue
            surface = optic.surfaces[index]
            position, rotation = surface_placement(surface)
            height = float(sag_at(surface.geometry, np.array([radius]))[0])
            center = position + height * rotation[:, 2]
            circles.append(Circle(f"surface_{index}", radius, center, rotation))
    return ReferenceGeometry([sheet for sheet in sheets if sheet], circles)
