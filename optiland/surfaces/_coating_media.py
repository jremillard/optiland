"""Keep the media of a surface's coating in step with the media of the surface."""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.coatings import FresnelCoating, ThinFilmCoating

if TYPE_CHECKING:
    from optiland.materials import BaseMaterial
    from optiland.surfaces.standard_surface import Surface


def refresh_coating_media(surface: Surface, old_material_post: BaseMaterial) -> None:
    """Give the coating of ``surface`` the present media of the surface.

    Coatings that do not depend on the media are left alone.

    Args:
        surface: The surface whose coating is updated.
        old_material_post: The ``material_post`` of the surface before the
            change that calls for this update.
    """
    model = surface.interaction_model
    coating = getattr(model, "coating", None)
    if isinstance(coating, FresnelCoating):
        model.coating = FresnelCoating(
            surface.material_pre,
            _substrate(surface, coating.material_post, old_material_post),
        )
    elif isinstance(coating, ThinFilmCoating):
        stack = coating.stack
        stack.incident_material = surface.material_pre
        stack.substrate_material = _substrate(
            surface, stack.substrate_material, old_material_post
        )


def _substrate(
    surface: Surface, substrate: BaseMaterial, old_material_post: BaseMaterial
) -> BaseMaterial:
    """Return the medium behind the coating of ``surface``.

    The rays leave a mirror in the medium they came from, so its
    ``material_post`` says nothing about what the coating lies on: only the
    coating knows that. A mirror coating that was made with ``material_post``
    itself, as ``coating="fresnel"`` is, keeps following it.

    Args:
        surface: The coated surface.
        substrate: The present substrate of the coating.
        old_material_post: The ``material_post`` before the change.

    Returns:
        The substrate the coating should have.
    """
    if surface.interaction_model.is_reflective and substrate != old_material_post:
        return substrate
    return surface.material_post
