"""Check that the image surface has the material of the image space.

First-order image-space quantities are stated in the medium behind the image surface.
A lens in air needs nothing: the image surface is in air by default. In an immersed
image space the image surface has to be given the material of the last gap.
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import optiland.backend as be

if TYPE_CHECKING:
    from optiland._types import BEArray, ScalarOrArray
    from optiland.surfaces.surface_group import SurfaceGroup


def _to_float(value: ScalarOrArray) -> float:
    return float(be.to_numpy(value).reshape(-1)[0])


def warn_if_image_medium_shifts_focus(
    surfaces: SurfaceGroup, y: BEArray, u: BEArray, wavelength: float
) -> None:
    """Warn if ``Paraxial.F2`` is off because of the material of the image surface.

    The ray is refracted at the image surface, so in another medium it seems to
    cross the axis elsewhere than it does in the last gap. This makes no
    difference if the image is in focus.

    Args:
        surfaces: The surfaces of the lens.
        y: Heights of a ray that enters parallel to the axis, at each surface.
        u: Slopes of that ray after each surface.
        wavelength: The wavelength of the ray in micrometers.
    """
    last_gap, image = (
        _to_float(surfaces[index].material_post.n(wavelength)) for index in (-2, -1)
    )
    if math.isclose(last_gap, image):
        return
    y_first, y_image, u_gap, u_image = map(_to_float, (y[0], y[-1], u[-2], u[-1]))
    if u_gap == 0 or u_image == 0:
        return
    error = abs(y_image / u_gap - y_image / u_image)
    if error > 1e-6 * abs(y_first / u_image):
        warnings.warn(
            "F2 is off, because the image surface has another refractive index than "
            "the space in front of it. Give the image surface the material of the "
            "image space, e.g. optic.surfaces[-1].material_post = "
            "optic.surfaces[-2].material_post.",
            stacklevel=3,
        )
