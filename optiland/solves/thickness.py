"""Thickness Solve Module

This module defines `ThicknessSolve`, an abstract base class for solves
that adjust surface positions to satisfy a condition.

Kramer Harrison, 2026
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod

import optiland.backend as be
from optiland.paraxial_path import require_global_z_geometry
from optiland.solves.base import BaseSolve


class ThicknessSolve(BaseSolve, ABC):
    """Abstract base class for thickness solves.

    This class provides the common structure for solves that aim to achieve a
    specific ray height at a given surface by adjusting the z-position of that
    surface and subsequent surfaces.

    Attributes:
        optic (Optic): The optic object.
        surface_idx (int): The index of the surface where the ray height
            is to be controlled.
        height (float): The target height of the ray on the specified surface.
    """

    def __init__(self, optic, surface_idx: int, height: float):
        """Initializes a ThicknessSolve object.

        Args:
            optic (Optic): The optic object.
            surface_idx (int): The index of the surface.
            height (float): The target height of the ray.
        """
        if surface_idx is None:
            raise ValueError("'surface_idx' argument must be provided.")
        super().__init__()
        self.optic = optic
        self.surface_idx = surface_idx
        self.height = height

    def scale_lengths(self, scale_factor: float) -> None:
        """Scales the target height.

        Args:
            scale_factor: The factor by which the optical system is scaled.
        """
        self.height = self.height * scale_factor

    @abstractmethod
    def _get_ray_y_u(self):
        """Gets the ray height (y) and slope (u) arrays for the relevant ray.

        Returns:
            tuple[np.ndarray, np.ndarray]: A tuple containing two arrays:
                - ya: ray heights at each surface.
                - ua: ray slopes at each surface.
        """
        pass  # pragma: no cover

    def apply(self):
        """Applies the thickness solve to the optic.

        This method calculates the necessary shift in z-position for the
        target surface and all subsequent surfaces to achieve the desired
        ray height. Since the shift can change the ray itself (it can move the
        stop, or change the size of the entrance pupil), this solve is
        iterative. If no shift gives the height, the surfaces stay where they
        are and a warning is issued.

        Raises:
            UnsupportedParaxialGeometryError: If the system's unfolded axial
                coordinate is not global z (folded or off-axis-entered
                systems), before any surface is mutated -- the computed
                offset is an unfolded axial distance and writing it into
                ``cs.z`` would move surfaces off their physical legs.
        """
        # Guard before any computation touches geometry: no partial mutation.
        require_global_z_geometry(self.optic.surfaces, "ThicknessSolve")

        y, u = self._get_ray_y_u()

        # Ensure surface_idx is within bounds for y and u
        if not (0 <= self.surface_idx < len(y) and 0 <= self.surface_idx < len(u)):
            raise IndexError(
                f"surface_idx {self.surface_idx} is out of bounds for ray data arrays "
                f"of length {len(y)}."
            )

        if y[self.surface_idx] is None:
            raise ValueError(f"Ray height at surface {self.surface_idx} is None. ")

        u_incident = u[0] if self.surface_idx == 0 else u[self.surface_idx - 1]

        if u_incident == 0:
            # Cannot apply thickness solve if ray is parallel to axis
            return

        offset = (self.height - y[self.surface_idx]) / u_incident

        num_surfaces_in_group = len(self.optic.surfaces)
        if not (0 <= self.surface_idx < num_surfaces_in_group):
            raise IndexError(
                f"surface_idx {self.surface_idx} is out of bounds for surface group "
                f"of length {num_surfaces_in_group}."
            )

        surfaces = self.optic.surfaces
        positions = [surface.geometry.cs.z for surface in surfaces[self.surface_idx :]]
        gap = surfaces[self.surface_idx - 1].thickness

        self._shift(offset)
        miss = y[self.surface_idx] - self.height
        if not self._correct(self._miss, self._shift, miss, offset):
            for i, z in enumerate(positions, start=self.surface_idx):
                surfaces[i].geometry.cs.z = z
            if self.surface_idx >= 2:
                surfaces[self.surface_idx - 1].thickness = gap
            warnings.warn(
                f"{type(self).__name__}: found no thickness that gives the ray "
                f"height {self.height} at surface {self.surface_idx}. The thickness "
                "was not changed.",
                stacklevel=2,
            )

    def _miss(self):
        """Return the distance of the ray from the target, and its largest height."""
        y, _ = self._get_ray_y_u()
        # not at the object, where the height can be very large
        heights = abs(be.to_numpy(y[1:]))
        return y[self.surface_idx] - self.height, float(heights.max())

    def _shift(self, offset):
        """Shift the solved surface and all subsequent surfaces along z."""
        for i in range(self.surface_idx, len(self.optic.surfaces)):
            surface = self.optic.surfaces[i]
            current_z = surface.geometry.cs.z
            new_z = current_z + offset
            surface.geometry.cs.z = new_z

        # Keep the stored gap in front of the shifted surface in step with the
        # new position, as every other edit of a gap does. A shift that
        # starts at surface 1 (or at the object) changes no such gap.
        if self.surface_idx >= 2:
            surfaces = self.optic.surfaces
            gap = (
                surfaces[self.surface_idx].geometry.cs.z
                - surfaces[self.surface_idx - 1].geometry.cs.z
            )
            surfaces[self.surface_idx - 1].thickness = float(
                be.to_numpy(gap).reshape(-1)[0]
            )

    def to_dict(self):
        """Returns a dictionary representation of the solve."""
        solve_dict = super().to_dict()
        solve_dict.update(
            {
                "surface_idx": self.surface_idx,
                "height": self.height,
            }
        )
        return solve_dict

    @classmethod
    def from_dict(cls, optic, data):
        """Creates a solve instance from a dictionary representation."""
        if cls is ThicknessSolve:
            raise TypeError(
                "ThicknessSolve is an abstract class and cannot be "
                "instantiated directly."
            )
        return cls(optic, data["surface_idx"], data["height"])


class MarginalRayHeightThicknessSolve(ThicknessSolve):
    """Solves for a target marginal ray height on a specific surface."""

    def _get_ray_y_u(self):
        """Gets the marginal ray height (y) and slope (u) arrays."""
        return self.optic.paraxial.marginal_ray()


class ChiefRayHeightThicknessSolve(ThicknessSolve):
    """Solves for a target chief ray height on a specific surface."""

    def _get_ray_y_u(self):
        """Gets the chief ray height (y) and slope (u) arrays."""
        return self.optic.paraxial.chief_ray()
