"""Paraxial Ray Tracer Module

This module contains the ParaxialRayTracer class, which is responsible for tracing
paraxial rays through an optical system.

Kramer Harrison, 2025
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.interactions.abbe_lens_interaction_model import _abbe_ray_matrix
from optiland.paraxial_path import (
    APPROXIMATE_DIAGNOSTIC_CODES,
    ParaxialDomainWarning,
    _is_abbe_lens,
    _power_follows_travel_direction,
    _surface_is_powered,
)
from optiland.rays.paraxial_rays import ParaxialRays
from optiland.raytrace.base import BaseRayTracer
from optiland.surfaces import ObjectSurface

if TYPE_CHECKING:
    from optiland._types import BEArray, ScalarOrArray
    from optiland.optic import Optic
    from optiland.paraxial_path import ParaxialPath

# Interactions that deflect a paraxial ray by more than the scalar sequence holds.
_DEFLECTING_INTERACTIONS = frozenset({"diffractive", "phase"})


@dataclass(frozen=True)
class _ScalarParaxialSequence:
    """Validated, orientation-corrected inputs of one scalar first-order op.

    This is the single source of truth shared by the explicit paraxial
    tracer (:meth:`ParaxialRayTracer.trace_generic`) and the ray-transfer
    matrix assembly (:meth:`optiland.paraxial.Paraxial.ray_transfer_matrix`),
    so the two public first-order APIs can never disagree on the same
    prescription because they selected different power conventions.

    Attributes:
        path: The :class:`~optiland.paraxial_path.ParaxialPath` snapshot the
            sequence was built from.
        positions: Signed unfolded axial surface positions (1-D).
        radii: Paraxial-effective radii of curvature: authored radii with
            the collinear orientation sign applied (infinities preserved
            exactly). Authored geometry is never mutated.
        focal_signs: Per-surface orientation sign to apply to an explicit
            paraxial surface's focal length.
        phase_deflections: Per-surface change of the slope per unit of height
            by a phase profile, or None for a surface without one.
        refractive_indices: Refractive index following each surface.
        surfaces: The surface objects, in trace order.
    """

    path: ParaxialPath
    positions: BEArray
    radii: BEArray
    focal_signs: tuple
    phase_deflections: tuple
    refractive_indices: BEArray
    surfaces: tuple


def _phase_deflections(
    surfaces: tuple, parity: tuple, n: BEArray, wavelength: float, reverse: bool
) -> tuple:
    """First-order deflection by the phase profile of each surface.

    A phase acts in the same way on light from both sides, so its sign follows the
    direction of travel, unlike the power of a curved surface.

    Args:
        surfaces: The surface objects, in trace order.
        parity: Reflection parity before each surface, in forward order.
        n: Refractive index following each surface, in trace order.
        wavelength: Wavelength in micrometers.
        reverse: Whether the trace order is the reversed one.

    Returns:
        For each surface, the change of the slope per unit of height, or None if
        the surface has no phase profile.
    """
    deflections = []
    for k, surface in enumerate(surfaces):
        model = surface.interaction_model
        if getattr(model, "interaction_type", None) != "phase":
            deflections.append(None)
            continue
        # Light leaves a mirror with the parity after it, which is the parity
        # before it for the reversed light.
        sign = parity[-1 - k] if reverse else parity[k]
        if model.is_reflective and not reverse:
            sign = -sign
        deflections.append(sign * model.paraxial_phase_deflection(wavelength) / n[k])
    return tuple(deflections)


class ParaxialRayTracer(BaseRayTracer):
    """Class to trace paraxial rays through an optical system"""

    def __init__(self, optic: Optic):
        """Initializes a ParaxialRayTracer instance.

        Args:
            optic: The optical system to be traced.
        """
        super().__init__(optic)

    def trace(self, Hy: ScalarOrArray, Py: ScalarOrArray, wavelength: ScalarOrArray):
        """Trace paraxial ray through the optical system based on specified field
        and pupil coordinates.

        The heights and slopes are stored on the surfaces. In a folded system,
        and in a system where light meets a lens from its other side (such as a
        thin lens behind a mirror), they are those of :meth:`trace_generic`,
        along the unfolded axis. If :meth:`trace_generic` does not support such a
        system, or if it has a grating or a phase surface, it is traced as if it
        had no folds and no reversed lenses, with a warning.

        Args:
            Hy: Normalized field coordinate.
            Py: Normalized pupil coordinate.
            wavelength: Wavelength of the light.

        """
        path = self.optic.surfaces.build_paraxial_path()
        EPL = self.optic.paraxial.EPL(path=path)
        EPD = self.optic.paraxial.EPD()

        y1 = Py * EPD / 2

        y0, z0 = self.optic.fields.require_definition().get_paraxial_object_position(
            self.optic, Hy, y1, EPL
        )
        # z0 is a global z (object frame); use the global entrance-pupil z so
        # both terms share a frame. EPL above stays relative — that is what
        # get_paraxial_object_position expects.
        epl_global = self.optic.paraxial.entrance_pupil_axial_position(path=path)
        u0 = (y1 - y0) / (epl_global - z0)
        rays = ParaxialRays(y0, u0, z0, wavelength)

        if not (path.is_folded_or_off_axis or self._has_reversed_power(path)):
            self.optic.surfaces.trace(rays)
        elif self._sequence_describes(path):
            self._trace_unfolded(rays, wavelength, path)
        else:
            warnings.warn(
                "paraxial.trace does not follow the folds of this system, or the "
                "side from which light meets its lenses: it has a grating, a "
                "phase surface or a geometry without a scalar paraxial model. Its "
                "heights and slopes are wrong after the first fold or reversed "
                "lens.",
                ParaxialDomainWarning,
                stacklevel=3,
            )
            self.optic.surfaces.trace(rays)

    def _has_reversed_power(self, path: ParaxialPath) -> bool:
        """Return True if the power of a surface has the sign opposite to its own.

        A surface does not know from which side a paraxial ray arrives, so a trace
        surface by surface would bend the ray the wrong way there.
        """
        return any(
            sign != 1.0 and _surface_is_powered(surface)
            for surface, sign in zip(
                self.optic.surfaces, self._power_signs(path), strict=True
            )
        )

    def _sequence_describes(self, path: ParaxialPath) -> bool:
        """Return True if the scalar sequence holds all that acts on a ray."""
        return all(
            d.code in APPROXIMATE_DIAGNOSTIC_CODES for d in path.diagnostics
        ) and not any(
            surface.interaction_model.interaction_type in _DEFLECTING_INTERACTIONS
            for surface in self.optic.surfaces
        )

    def _trace_unfolded(
        self, rays: ParaxialRays, wavelength: float, path: ParaxialPath
    ) -> None:
        """Trace rays along the unfolded axis and record them on the surfaces.

        Tracing surface by surface needs the next vertex on the global z line,
        which a fold leaves, and light that meets each lens from its front.

        Args:
            rays: The rays in object space, changed in place.
            wavelength: Wavelength in micrometers.
            path: The beam path of the system.
        """
        shape = (-1, be.size(rays.y))
        heights, slopes = self.trace_generic(
            rays.y, rays.u, rays.z, wavelength, path=path
        )
        for surface, y, u in zip(
            self.optic.surfaces,
            heights.reshape(shape),
            slopes.reshape(shape),
            strict=True,
        ):
            rays.y, rays.u = y, u
            rays.record_on_surface(surface)

    def trace_generic(
        self,
        y: BEArray | float,
        u: BEArray | float,
        z: BEArray | float,
        wavelength: float,
        reverse: bool = False,
        skip: int = 0,
        path: ParaxialPath | None = None,
    ) -> tuple[BEArray, BEArray]:
        """
        Trace generically-defined paraxial rays through the optical system.

        Args:
            y: The initial height(s) of the rays.
            u: The initial slope(s) of the rays.
            z: The initial axial position(s) of the rays.
            wavelength: The wavelength of the rays.
            reverse: If True, trace the rays in reverse
                direction. Defaults to False.
            skip: The number of surfaces to skip during
                tracing. Defaults to 0.
            path: Optional prebuilt :class:`ParaxialPath` for the current
                geometry, so a high-level operation making several traces
                pays the path construction once. Must be a fresh snapshot
                of the surfaces being traced -- never one built before a
                geometry mutation.

        Returns:
            tuple: A tuple containing the final height(s) and slope(s) of the
                rays after tracing.
        """
        y_ = self._process_input(y)
        u_ = self._process_input(u)
        z_ = self._process_input(z)

        sequence = self.prepare_scalar_sequence(
            wavelength,
            path=path,
            reverse=reverse,
            operation="paraxial ray tracing",
        )
        R = sequence.radii
        n = sequence.refractive_indices
        pos = sequence.positions
        surfs = sequence.surfaces
        f_signs = sequence.focal_signs

        power = be.diff(n, prepend=be.array([n[0]])) / R

        heights = []
        slopes = []

        for k in range(skip, len(R)):
            if isinstance(surfs[k], ObjectSurface):
                heights.append(be.copy(y_))
                slopes.append(be.copy(u_))
                continue

            # propagate to surface through the medium before it
            t = pos[k] - z_
            z_ = pos[k]
            medium = surfs[k].material_post if reverse else surfs[k].material_pre
            y_, u_ = medium.propagation_model.paraxial_transfer(y_, u_, t)

            # reflect or refract
            if _is_abbe_lens(surfs[k]):
                f = f_signs[k] * surfs[k].interaction_model.f
                A, B, C, D = _abbe_ray_matrix(f, n[k - 1], n[k])
                y_, u_ = A * y_ + B * u_, C * y_ + D * u_
            elif surfs[k].interaction_model.is_reflective:
                if surfs[k].surface_type == "paraxial":
                    f = f_signs[k] * surfs[k].interaction_model.f
                    f = -f if reverse else f
                    u_ = -u_ - y_ / f
                else:
                    u_ = -u_ - 2 * y_ / R[k]
            else:
                if surfs[k].surface_type == "paraxial":
                    f = f_signs[k] * surfs[k].interaction_model.f
                    u_ = (n[k - 1] * u_ - y_ / f) / n[k]
                else:
                    u_ = (n[k - 1] * u_ - y_ * power[k]) / n[k]

            # The phase acts at the same height as the surface, y_ is unchanged.
            if sequence.phase_deflections[k] is not None:
                u_ = u_ + sequence.phase_deflections[k] * y_

            heights.append(be.copy(y_))
            slopes.append(be.copy(u_))

        heights = be.array(heights).reshape(-1, 1)
        slopes = be.array(slopes).reshape(-1, 1)

        return heights, slopes

    def prepare_scalar_sequence(
        self,
        wavelength: float,
        *,
        path: ParaxialPath | None = None,
        reverse: bool = False,
        operation: str = "scalar paraxial analysis",
    ) -> _ScalarParaxialSequence:
        """Build the validated scalar sequence shared by all first-order APIs.

        Exactly one of these preparation steps runs per scalar first-order
        operation (explicit trace or matrix assembly):

        1. a fresh :class:`~optiland.paraxial_path.ParaxialPath` is built
           when none is supplied;
        2. folded/off-axis paths are validated against the supported scalar
           domain (``path.require_scalar_paraxial``);
        3. straight paths surface their scalar-approximation advisories
           (``path.warn_scalar_approximations``);
        4. authored radii and explicit focal lengths of centered/collinear
           powered surfaces are mapped to paraxial-effective values via the
           collinear orientation policy
           (``path.effective_orientation_signs``), preserving radius
           infinities exactly -- genuinely oblique surfaces are never
           re-signed by a heuristic. Refracting thin lenses and Abbe lenses
           have the same power from both sides, so their focal lengths take
           the sign of the travel direction (``path.parity_before``) instead,
           as does the deflection by a phase profile;
        5. the reverse transformation is applied exactly once when
           requested.

        Args:
            wavelength: Wavelength in micrometers for the refractive indices.
            path: Optional prebuilt path snapshot to reuse. Must be fresh
                for the surfaces being traced.
            reverse: Whether to produce the reversed (image-to-object)
                sequence.
            operation: Operation name used in diagnostics and warnings.

        Returns:
            The assembled :class:`_ScalarParaxialSequence`.

        Raises:
            UnsupportedParaxialGeometryError: If the geometry lies outside
                the supported scalar folded domain (and no seed scope is
                active).
        """
        surface_group = self.optic.surfaces
        if path is None:
            path = surface_group.build_paraxial_path()

        R = surface_group.paraxial_radii
        n = surface_group.n(wavelength)
        pos = be.ravel(path.axial_positions)
        surfaces = tuple(surface_group.surfaces)

        if path.is_folded_or_off_axis:
            # The scalar folded model is only defined on its supported
            # domain; reject anything outside it rather than returning
            # plausible numbers.
            path.require_scalar_paraxial(operation)
        else:
            # Tilted or decentered surfaces on a straight chain are still
            # ignored by the scalar model (historical behavior); surface
            # that as a warning rather than staying silent.
            path.warn_scalar_approximations(operation)

        # A powered surface on an odd-parity leg, or one authored with its
        # local +z against the beam, needs its paraxial power sign
        # corrected: R_eff = parity * sgn(z_axis . d_in) * R_authored --
        # applied to every centered/collinear surface, on straight and
        # folded paths alike (see effective_orientation_signs for the
        # oblique-surface policy). Authored radii are never mutated;
        # infinities are preserved to keep +inf/-inf output unchanged.
        # Real-ray geometry is untouched. The canonical default authoring
        # has every sign equal to +1, so the sign application is skipped
        # entirely and the authored values pass through bit-for-bit.
        # Abbe lenses and refracting thin lenses take the sign of the travel
        # direction (see _power_signs); their radii are infinite.
        f_signs = self._power_signs(path)
        if any(s != 1.0 for s in f_signs):
            sign = be.array(list(f_signs))
            R = be.where(be.isfinite(R), sign * R, R)

        if reverse:
            # The reverse transform (flip order, negate radii, mirror
            # positions, roll indices) is a pure 1-D map of the forward
            # paraxial system, so it applies to the orientation-corrected
            # effective values exactly as it did to the authored ones --
            # the orientation sign must not be applied a second time.
            R = -be.flip(R)
            n = be.roll(n, shift=1)
            n = be.flip(n)
            pos = pos[-1] - be.flip(pos)
            surfaces = surfaces[::-1]
            f_signs = f_signs[::-1]

        return _ScalarParaxialSequence(
            path=path,
            positions=pos,
            radii=R,
            focal_signs=f_signs,
            phase_deflections=_phase_deflections(
                surfaces, path.parity_before, n, wavelength, reverse
            ),
            refractive_indices=n,
            surfaces=surfaces,
        )

    def _power_signs(self, path: ParaxialPath) -> tuple[float, ...]:
        """Sign that maps the power of each surface to that along the unfolded axis.

        Abbe lenses and refracting thin lenses are symmetric: they focus along the
        direction of travel, whichever way their local axis points. Other surfaces
        follow their orientation to the beam.

        Args:
            path: The beam path of the system.

        Returns:
            One sign per surface, 1.0 where the power is used as authored.
        """
        surfaces = self.optic.surfaces.surfaces
        signs = path.effective_orientation_signs() or (1.0,) * len(surfaces)
        return tuple(
            float(parity if _power_follows_travel_direction(surface) else sign)
            for surface, sign, parity in zip(
                surfaces, signs, path.parity_before, strict=True
            )
        )

    def _process_input(self, x: BEArray | float) -> BEArray:
        """
        Process input to ensure it is a numpy array.

        Args:
            x (float or array-like): The input to process.

        Returns:
            np.ndarray: The processed input.
        """
        if isinstance(x, int | float):
            return be.array([x])
        else:
            return be.array(x)
