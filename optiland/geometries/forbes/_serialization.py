"""Saving and loading of Forbes surfaces."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import optiland.backend as be

if TYPE_CHECKING:
    from collections.abc import Callable

    from .geometry import ForbesGeometryBase


def _number(value: Any) -> float:
    """Return a number, or a tensor or array with one element, as a float."""
    return float(be.to_numpy(value).item())


def geometry_to_dict(geometry: ForbesGeometryBase, terms: dict) -> dict[str, Any]:
    """Return the current state of a geometry as a dictionary for JSON.

    ``geometry.surface_config`` holds the values of the construction. Variables,
    pickups and setters change the attributes of the geometry only.

    Args:
        geometry: The geometry.
        terms: Its coefficients. Those with tuples as keys are saved as a list of
            (key, value) pairs, because the keys of a JSON object are strings.

    Returns:
        The dictionary representation of the geometry.
    """
    if any(isinstance(key, tuple) for key in terms):
        saved_terms = [[list(key), _number(value)] for key, value in terms.items()]
    else:
        saved_terms = {int(key): _number(value) for key, value in terms.items()}
    automatic = geometry.normalization_mode == "auto"
    never_updated = automatic and geometry.surface_config.norm_radius is None
    geometry_dict = {
        "type": geometry.__class__.__name__,
        "cs": geometry.cs.to_dict(),
        "surface_config": {
            "radius": _number(geometry.radius),
            "conic": _number(geometry.k),
            "norm_radius": None if never_updated else _number(geometry.norm_radius),
            "terms": saved_terms,
        },
        "solver_config": asdict(geometry.solver_config),
    }
    if automatic:
        geometry_dict["normalization_mode"] = "auto"
    return geometry_dict


def surface_config_data(data: dict[str, Any], read_key: Callable) -> dict[str, Any]:
    """Return the arguments of the ``ForbesSurfaceConfig`` of a saved geometry.

    Args:
        data: The dictionary representation of the geometry.
        read_key: Turns a key of the coefficients, as JSON returns it, into the
            key that the geometry uses.

    Returns:
        The arguments, with the coefficients as a dictionary.
    """
    config = dict(data["surface_config"])
    terms = config.get("terms") or {}
    pairs = terms.items() if isinstance(terms, dict) else terms
    config["terms"] = {read_key(key): value for key, value in pairs}
    return config


def with_normalization_mode(
    geometry: ForbesGeometryBase, data: dict[str, Any]
) -> ForbesGeometryBase:
    """Set the saved normalization mode of a loaded geometry, and return it.

    A saved radius alone looks as if the user had given it. Files of earlier
    versions have only the radius, which then stays fixed.
    """
    mode = data.get("normalization_mode", geometry.normalization_mode)
    geometry.normalization_mode = mode
    return geometry
