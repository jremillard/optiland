"""CODE V decenters and tilts

Places the surfaces of a parsed .seq file whose coordinate axes are moved by
``XDE``, ``YDE``, ``ZDE``, ``ADE``, ``BDE`` and ``CDE``.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

from optiland.fileio.oslo.reader.coordinates import surface_coordinates

# The OSLO keys of the CODE V decenters. Both programs shift first and then tilt
# about the new axes in the order x, y, z, with left-handed x and y tilts and a
# right-handed z tilt, and in both the later surfaces follow.
_OSLO_KEYS: dict[str, str] = {
    "xde": "DCX",
    "yde": "DCY",
    "zde": "DCZ",
    "ade": "TLA",
    "bde": "TLB",
    "cde": "TLC",
}

# Commands that change which axes a surface uses, with or without a decenter.
_UNSUPPORTED_REFERENCES = ("RET", "GLB")

# CODE V writes an object at infinity as a very large distance.
_OBJECT_INFINITY = 1e10


def _moves_axes(surf: dict[str, Any]) -> bool:
    """Return True if a parsed surface has a non-zero decenter or tilt."""
    return any(float(surf.get(key, 0.0)) != 0.0 for key in _OSLO_KEYS)


def _check_supported(index: int, surf: dict[str, Any]) -> None:
    """Raise ``NotImplementedError`` for a decenter that cannot be placed.

    Reading the file without it would silently give another lens.
    """
    kind = surf.get("decenter_type")
    if kind in _UNSUPPORTED_REFERENCES or (kind == "REV" and _moves_axes(surf)):
        raise NotImplementedError(
            f"Surface {index}: the CODE V decenter type {kind} is not supported."
        )
    if kind != "BEN" or not _moves_axes(surf):
        return
    if surf.get("material") != "mirror":
        raise NotImplementedError(
            f"Surface {index}: BEN is supported only on a mirror (REFL)."
        )
    if surf.get("cde") or (surf.get("ade") and surf.get("bde")):
        raise NotImplementedError(
            f"Surface {index}: BEN is supported only with a tilt about one axis, "
            "ADE or BDE."
        )


def _to_oslo_record(index: int, surf: dict[str, Any]) -> dict[str, Any]:
    """Describe the position of one surface with the equivalent OSLO keys."""
    kind = surf.get("decenter_type")
    thickness = float(surf.get("thickness", 0.0))
    if index == 0 and abs(thickness) >= _OBJECT_INFINITY:
        thickness = math.copysign(math.inf, thickness)
    record: dict[str, Any] = {"TH": thickness}
    # Surface 1 is the global origin. A basic decenter of the object moves it
    # together with the object, so nothing moves relative to it.
    if not _moves_axes(surf) or (index == 0 and kind != "DAR"):
        return record
    for key, oslo_key in _OSLO_KEYS.items():
        record[oslo_key] = float(surf.get(key, 0.0))
    if kind == "DAR":
        record["RCO"] = index
    elif kind == "BEN":
        record["BEN"] = True
        record["material"] = "RFL"
    return record


def surface_poses(surfaces: list[dict[str, Any]]) -> list[dict[str, float]] | None:
    """Find the absolute position and orientation of every surface.

    A decenter (``XDE``, ``YDE``, ``ZDE``, then the tilts ``ADE``, ``BDE``,
    ``CDE`` about the new axes) moves the surface and all surfaces after it.
    With ``DAR`` (decenter and return) it moves only the surface itself. With
    ``BEN`` (decenter and bend) the tilt is applied a second time after the
    mirror, so that the axis follows the reflected beam. A positive ``ADE`` or
    ``BDE`` is a left-handed rotation about x or y, a positive ``CDE`` a
    right-handed one about z.

    Args:
        surfaces: The parsed surfaces in order, from the object to the image.

    Returns:
        The arguments ``x``, ``y``, ``z``, ``rx``, ``ry`` and ``rz`` of
        ``optic.surfaces.add()`` for each surface, or None if no surface is
        decentered or tilted.

    Raises:
        NotImplementedError: If a surface uses ``REV``, ``RET`` or ``GLB``, or
            ``BEN`` other than on a mirror tilted about one axis.
    """
    for index, surf in enumerate(surfaces):
        _check_supported(index, surf)
    if not any(_moves_axes(surf) for surf in surfaces):
        return None
    records = {i: _to_oslo_record(i, surf) for i, surf in enumerate(surfaces)}
    with warnings.catch_warnings():
        # At ry = 90 degrees, as after a 45 degree fold, rx and rz are not unique,
        # but the pair that is returned still gives the right orientation.
        warnings.filterwarnings("ignore", message="Gimbal lock", category=UserWarning)
        poses = surface_coordinates(records, 1.0)
    return [poses[i] for i in range(len(surfaces))]
