"""Zemax fields

Deduplicates and orders the field columns read from a .zmx file, and applies
its telecentric object space.

Kramer Harrison, 2024
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

from optiland.fields.field_types import AngleField

if TYPE_CHECKING:
    from optiland.optic import Optic

_COLUMN_KEYS = (
    "weights",
    "vignette_decenter_x",
    "vignette_decenter_y",
    "vignette_compress_x",
    "vignette_compress_y",
    "vignette_tangent_angle",
)


def finalize_fields(fields: dict[str, Any], declared_count: int | None) -> None:
    """Deduplicate fields by (x, y) and sort them by y-coordinate, in place.

    Args:
        fields: The field columns of the data model.
        declared_count: The field count declared in the file, or None. If
            None, ``num_fields`` is set to the number of remaining fields.
    """
    if "x" not in fields or "y" not in fields:
        return

    keys = ["x", "y"] + [extra for extra in _COLUMN_KEYS if extra in fields]
    zipped = list(zip(*(fields[k] for k in keys), strict=False))

    seen = set()
    unique = []
    for item in zipped:
        xy = item[:2]
        if xy not in seen:
            seen.add(xy)
            unique.append(item)

    sorted_items = sorted(unique, key=lambda it: it[1])

    if sorted_items:
        unzipped = list(zip(*sorted_items, strict=False))
        for i, k in enumerate(keys):
            fields[k] = list(unzipped[i])
    if declared_count is None:
        fields["num_fields"] = len(fields["x"])


def make_telecentric(optic: Optic) -> None:
    """Make the object space of a lens telecentric, if it can then be traced.

    Optiland launches telecentric beams only from a finite object, with field
    heights and an aperture that fixes the cone of light. With other settings
    this warns and leaves the lens as it is, so that it can still be traced.

    Args:
        optic: The lens, with its surfaces, aperture and fields set.
    """
    if optic.object_surface.is_infinite:
        reason = "the object is at infinity"
    elif isinstance(optic.fields.field_definition, AngleField):
        reason = "the fields are angles"
    elif not optic.aperture.supports_telecentric:
        reason = f"the aperture type is '{optic.aperture.ap_type}'"
    else:
        optic.obj_space_telecentric = True
        return
    warnings.warn(
        "The file has a telecentric object space, which Optiland does not "
        f"support when {reason}; the lens is loaded without it, and its "
        "chief rays are not parallel to the axis in object space.",
        stacklevel=3,
    )
