"""Keep the media of a surface's coating in step with the media of the surface."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import TYPE_CHECKING

from optiland.coatings import FresnelCoating, ThinFilmCoating

if TYPE_CHECKING:
    from optiland.surfaces.standard_surface import Surface


def refresh_coating_media(surface: Surface) -> None:
    """Give the coating of ``surface`` the present media of the surface.

    The coating is replaced, not changed: the caller's object may also be the
    coating of another surface, between other media. Only the media are separate;
    the list of layers stays the caller's, so edits of the design still arrive.
    Coatings that do not depend on the media are left alone.

    Args:
        surface: The surface whose coating is updated.
    """
    model = surface.interaction_model
    coating = getattr(model, "coating", None)
    if isinstance(coating, FresnelCoating):
        surface.set_fresnel_coating()
    elif isinstance(coating, ThinFilmCoating):
        coating = copy.copy(coating)
        coating.material_pre = surface.material_pre
        coating.material_post = surface.material_post
        coating.stack = replace(
            coating.stack,
            incident_material=surface.material_pre,
            substrate_material=surface.material_post,
        )
        model.coating = coating
