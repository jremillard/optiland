"""Tells the chief ray from the ray past a fold of the pupil.

With growing launch height, the ray of a wide field moves across the stop, turns
round near the edge of the front lenses, and comes back. Two rays then hit the same
point of the stop. The ray of the lens is the one that follows from the axis with
growing field. The other one is past the fold: it sees the stop mirrored, so the
determinant of its Jacobian has the other sign. A solver that starts from a paraxial
value past the fold ends there.

A ray that comes back across the axis of the stop is mirrored in both directions. The
determinant then has the sign of the chief ray, but the trace of the Jacobian has not.
On the axis, such rays form a whole ring. A solver that starts from the chief ray of a
wide field can end on it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.rays.ray_aiming._solve_state import is_mirrored
from optiland.rays.ray_aiming.registry import create_ray_aimer

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.optic import Optic
    from optiland.rays.ray_aiming.parameterization import SolveReport


class PupilFold:
    """Finds the solved rays that are past a fold of the pupil.

    Attributes:
        optic: The optical system.
        jacobian_at: Measures the Jacobian ``(J11, J12, J21, J22)`` of the stop point
            at launch states: ``jacobian_at(launch, wavelengths, stop_idx, is_inf)``.
    """

    def __init__(self, optic: Optic, jacobian_at: Callable[..., tuple]) -> None:
        """Initialize the check.

        Args:
            optic: The optical system.
            jacobian_at: See the class docstring.
        """
        self.optic = optic
        self.jacobian_at = jacobian_at

    def rays_past(
        self,
        launch: tuple,
        report: SolveReport,
        wavelengths: Any,
        stop_idx: int,
        is_inf: bool,
    ) -> np.ndarray:
        """Mask of the solved rays that are past a fold.

        The solve gives the sign without a traced ray. Only for a ray that it makes
        suspect, the Jacobian is measured, and compared with the one on the axis,
        because mirrors before the stop can mirror it for all rays. A ray past two folds
        in the same direction sees the stop upright again, so it is not found.

        Args:
            launch: The solved launch states ``(x, y, z, L, M, N)``.
            report: The report of the solve.
            wavelengths: Wavelengths of the rays in microns.
            stop_idx: Index of the stop surface.
            is_inf: Whether the object is at infinity.

        Returns:
            np.ndarray: One boolean per ray. False for a ray without a solution.
        """
        if report.converged_mask is None or report.mirrored_mask is None:
            return np.zeros(report.num_rays, dtype=bool)
        suspect = report.converged_mask & report.mirrored_mask
        if not suspect.any():
            return suspect
        measured = self.jacobian_at(launch, wavelengths, stop_idx, is_inf)
        suspect = suspect & is_mirrored(measured)
        if not suspect.any():
            return suspect
        wavelength = be.as_array_1d(wavelengths)[:1]
        zero = (be.array([0.0]), be.array([0.0]))
        axis = create_ray_aimer("paraxial", self.optic).aim_rays(zero, wavelength, zero)
        on_axis = self.jacobian_at(axis, wavelength, stop_idx, is_inf)
        return suspect & is_mirrored(measured, on_axis)


def aim_from_chief(
    optic: Optic, request: tuple, launch: tuple, **options: Any
) -> tuple:
    """Aim again with the robust aimer, whose chief rays are not past a fold.

    Args:
        optic: The optical system.
        request: The arguments of ``aim_rays``: fields, wavelengths, pupil coordinates.
        launch: The launch states to keep if this does not reach every ray.
        **options: Arguments of the robust aimer.

    Returns:
        tuple: The launch states ``(x, y, z, L, M, N)``.
    """
    try:
        aimed = create_ray_aimer("robust", optic, **options).aim_rays(*request)
    except ValueError:
        return launch
    return aimed if bool(be.all(be.isfinite(aimed[0]))) else launch
