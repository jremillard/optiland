"""Saving and loading of NURBS surfaces."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.base import BaseGeometry

if TYPE_CHECKING:
    from .nurbs_geometry import NurbsGeometry


def _plain(value: Any) -> Any:
    """A number, array or tensor as plain Python numbers; None stays None."""
    return None if value is None else be.to_numpy(value).tolist()


def nurbs_to_dict(geometry: NurbsGeometry) -> dict[str, Any]:
    """Converts the NURBS geometry to a dictionary.

    The control net is stored as it is, also if it is the fit of a conic,
    because it may have been changed since the fit.

    Args:
        geometry (NurbsGeometry): The geometry.

    Returns:
        dict: The dictionary representation of the geometry.
    """
    geometry_dict = BaseGeometry.to_dict(geometry)
    geometry_dict.update(
        {
            "radius": _plain(geometry.radius),
            "conic": _plain(geometry.k),
            "nurbs_norm_x": _plain(geometry.nurbs_norm_x),
            "nurbs_norm_y": _plain(geometry.nurbs_norm_y),
            "normalization_mode": geometry.normalization_mode,
            "x_center": _plain(geometry.x_center),
            "y_center": _plain(geometry.y_center),
            "control_points": _plain(geometry.P),
            "weights": _plain(geometry.W),
            "u_degree": geometry.p,
            "v_degree": geometry.q,
            "u_knots": _plain(geometry.U),
            "v_knots": _plain(geometry.V),
            "is_fitted": geometry.is_fitted,
            "tol": geometry.tol,
            "max_iter": geometry.max_iter,
            "max_stall": geometry.max_stall,
        }
    )
    if geometry.is_fitted:
        geometry_dict["n_points_u"] = geometry.P_size_u
        geometry_dict["n_points_v"] = geometry.P_size_v
    return geometry_dict


def nurbs_from_dict(cls: type[NurbsGeometry], data: dict[str, Any]) -> NurbsGeometry:
    """Creates a NURBS geometry from a dictionary.

    Args:
        cls (type): The class to create.
        data (dict): The dictionary representation of the geometry.

    Returns:
        NurbsGeometry: The geometry, with the control net of the saved one.

    Raises:
        ValueError: If the dictionary does not hold the shape, as in files
            written before the shape of NURBS surfaces was saved.
    """
    required_keys = {"cs", "radius", "control_points"}
    if not required_keys.issubset(data):
        missing = sorted(required_keys - data.keys())
        raise ValueError(f"Missing required keys of a NURBS surface: {missing}")

    arrays = {
        name: be.array(data[name]) if data.get(name) is not None else None
        for name in ("control_points", "weights", "u_knots", "v_knots")
    }
    options = {
        name: data[name]
        for name in (
            "conic",
            "nurbs_norm_x",
            "nurbs_norm_y",
            "x_center",
            "y_center",
            "u_degree",
            "v_degree",
            "n_points_u",
            "n_points_v",
            "tol",
            "max_iter",
            "max_stall",
        )
        if name in data
    }
    geometry = cls(
        CoordinateSystem.from_dict(data["cs"]), data["radius"], **options, **arrays
    )
    geometry.normalization_mode = data.get("normalization_mode", "manual")
    if data.get("is_fitted", False):
        # The net is given here, but a later fit may still replace it.
        geometry.is_fitted = True
        geometry.P_size_u = data["n_points_u"]
        geometry.P_size_v = data["n_points_v"]
    return geometry
