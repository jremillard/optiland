"""Scattering inside a medium, with the Henyey-Greenstein phase function.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.nonsequential._utils import as_float

if TYPE_CHECKING:
    from optiland.nonsequential.materials.nsq_material import NSQMaterial
    from optiland.nonsequential.ray_bundle import NSQRayBundle


@dataclass(frozen=True)
class VolumeScatter:
    """How a medium scatters light in its bulk.

    A ray travels a random distance between scattering events, exponentially
    distributed with mean ``1 / coefficient``, and each event turns it by an
    angle drawn from the Henyey-Greenstein phase function. Both parameters
    may be PyTorch tensors that require gradients. Neither depends on the
    wavelength.

    Attributes:
        coefficient: Scattering coefficient [1/mm], zero or positive.
        anisotropy: Mean cosine of the scattering angle, strictly between -1
            and 1. 0 scatters evenly in all directions, values near 1 mostly
            forward.
    """

    coefficient: Any
    anisotropy: Any = 0.0

    def __post_init__(self) -> None:
        """Check the parameters.

        Raises:
            ValueError: If ``coefficient`` is negative or not finite, or
                ``anisotropy`` is not strictly between -1 and 1.
        """
        coefficient = as_float(self.coefficient)
        if not 0.0 <= coefficient < float("inf"):
            raise ValueError(
                f"coefficient must be finite and not negative, got {coefficient}."
            )
        anisotropy = as_float(self.anisotropy)
        if not -1.0 < anisotropy < 1.0:
            raise ValueError(
                f"anisotropy must be strictly between -1 and 1, got {anisotropy}."
            )


def scatter_parameters(material: NSQMaterial | None) -> tuple[Any, Any]:
    """Scattering coefficient [1/mm] and anisotropy of a medium.

    Args:
        material: The medium; ``None`` is vacuum.

    Returns:
        ``(coefficient, anisotropy)``, both zero if the medium does not
        scatter.
    """
    scatter = None if material is None else material.volume_scatter
    if scatter is None:
        return 0.0, 0.0
    return scatter.coefficient, scatter.anisotropy


def enter_medium(
    rays: NSQRayBundle,
    mask: Any,
    in_back: Any,
    front: NSQMaterial,
    back: NSQMaterial,
) -> None:
    """Give rays that just met an interface the scattering of their medium.

    Does nothing in a scene without a scattering medium.

    Args:
        rays: Ray bundle, changed in place.
        mask: Rays to update, shape (N,).
        in_back: True where the ray continues in ``back``, shape (N,).
        front: Medium in front of the interface.
        back: Medium behind the interface.
    """
    if rays.scatter_coefficient is None:
        return
    fields = ("scatter_coefficient", "scatter_anisotropy")
    values = zip(scatter_parameters(front), scatter_parameters(back), strict=True)
    for name, (at_front, at_back) in zip(fields, values, strict=True):
        current = getattr(rays, name)
        ones = be.ones_like(current)
        new = be.where(in_back, at_back * ones, at_front * ones)
        setattr(rays, name, be.where(mask, new, current))
