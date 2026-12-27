"""Ray Operands Module

This module provides a class that calculates various ray tracing values for an
optical system. It is used in conjunction with the optimization module to
optimize optical systems.

Kramer Harrison, 2024
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland import wavefront
from optiland.coordinate_system import transform
from optiland.distribution import GaussianQuadrature

if TYPE_CHECKING:
    from collections.abc import Sequence


def _angle_of_incidence(
    L: be.ndarray,
    M: be.ndarray,
    N: be.ndarray,
    nx: be.ndarray,
    ny: be.ndarray,
    nz: be.ndarray,
) -> be.ndarray:
    """Return a scalar unsigned angle in degrees without detaching gradients."""
    dot = be.abs(L * nx + M * ny + N * nz)
    cross = be.stack([M * nz - N * ny, N * nx - L * nz, L * ny - M * nx])
    # atan2 avoids acos' precision loss and singular derivative near normal incidence.
    angle = be.arctan2(be.linalg.norm(cross, axis=0), dot)
    return be.reshape(be.rad2deg(angle), ())


def _spot_mean(values: be.ndarray, weights: be.ndarray | None) -> be.ndarray:
    """Return the mean over the rays that are not NaN.

    Args:
        values: One value per ray.
        weights: One non-negative weight per ray, or None for equal weights.
    """
    # `be.mean` is not NaN-consistent across backends: torch skips NaNs, while
    # numpy propagates them.
    if weights is None:
        return be.nanmean(values)
    valid = ~be.isnan(values)
    weights = be.where(valid, weights, be.zeros_like(weights))
    values = be.where(valid, values, be.zeros_like(values))
    return be.sum(weights * values) / be.sum(weights)


def _pooled_rms_spot(
    xs: list[be.ndarray],
    ys: list[be.ndarray],
    ray_weights: list[be.ndarray] | None,
    wave_weights: Sequence[float],
    reference: int,
) -> tuple[be.ndarray, bool]:
    """Return the RMS size of the spots of several wavelengths taken together.

    NaN rays are left out; the caller applies its NaN policy. A wavelength of
    weight zero has no effect, but its centroid can still be the center.

    Args:
        xs: The x of the rays, one array per wavelength.
        ys: The y of the rays, matching ``xs``.
        ray_weights: The weight of each ray, matching ``xs``, or None for equal
            weights.
        wave_weights: The weight of each wavelength.
        reference: Index of the wavelength whose centroid is the center.

    Returns:
        The RMS spot size, and whether a ray that it depends on is NaN.

    Raises:
        ValueError: If every wavelength has the weight zero.
    """
    pooled = [i for i, weight in enumerate(wave_weights) if weight > 0]
    if not pooled:
        raise ValueError("rms_spot_size needs a wavelength with a non-zero weight.")
    center_weights = None if ray_weights is None else ray_weights[reference]
    center_x = _spot_mean(xs[reference], center_weights)
    center_y = _spot_mean(ys[reference], center_weights)
    r2 = [(xs[i] - center_x) ** 2 + (ys[i] - center_y) ** 2 for i in pooled]

    weights = None
    if ray_weights is not None or len({wave_weights[i] for i in pooled}) > 1:
        rays = ray_weights or [be.ones_like(x) for x in xs]
        weights = be.concatenate([wave_weights[i] * rays[i] for i in pooled])
    used = {reference, *pooled}
    has_nan = any(be.any(be.isnan(v[i])) for v in (xs, ys) for i in used)
    return be.sqrt(_spot_mean(be.concatenate(r2), weights)), has_nan


def _local_spot(optic, surface_number: int) -> tuple[be.ndarray, be.ndarray]:
    """Return the x and y of the last trace along the axes of a surface."""
    surfaces = optic.surfaces
    x, y, _ = transform(
        surfaces.x[surface_number, :],
        surfaces.y[surface_number, :],
        surfaces.z[surface_number, :],
        surfaces[surface_number],
    )
    return x, y


class RayOperand:
    """A class that provides static methods for performing ray tracing
        calculations on an optic.

    Methods:
        x_intercept: Calculates the x-coordinate of the intercept point on a
            specific surface.
        y_intercept: Calculates the y-coordinate of the intercept point on a
            specific surface.
        z_intercept: Calculates the z-coordinate of the intercept point on a
            specific surface.
        L: Calculates the direction cosine L of the ray on a specific surface.
        M: Calculates the direction cosine M of the ray on a specific surface.
        N: Calculates the direction cosine N of the ray on a specific surface.
        rms_spot_size: Calculates the root mean square (RMS) spot size on a
            specific surface.
        OPD_difference: Calculates the optical path difference (OPD)
            difference for a given ray distribution.

    """

    @staticmethod
    def x_intercept(optic, surface_number, Hx, Hy, Px, Py, wavelength):
        """Calculates the x-coordinate of the intercept point on a specific
            surface.

        Args:
            optic: The optic object.
            surface_number: The number of the surface.
            Hx: The normalized x field coordinate.
            Hy: The normalized y field coordinate.
            Px: The normalized x pupil coordinate.
            Py: The normalized y pupil coordinate.
            wavelength: The wavelength of the ray.

        Returns:
            The x-coordinate of the intercept point.

        """
        optic.trace_generic(Hx, Hy, Px, Py, wavelength)
        return optic.surfaces.x[surface_number, 0]

    @staticmethod
    def y_intercept(optic, surface_number, Hx, Hy, Px, Py, wavelength):
        """Calculates the y-coordinate of the intercept point on a specific
            surface.

        Args:
            optic: The optic object.
            surface_number: The number of the surface.
            Hx: The normalized x field coordinate.
            Hy: The normalized y field coordinate.
            Px: The normalized x pupil coordinate.
            Py: The normalized y pupil coordinate.
            wavelength: The wavelength of the ray.

        Returns:
            The y-coordinate of the intercept point.

        """
        optic.trace_generic(Hx, Hy, Px, Py, wavelength)
        return optic.surfaces.y[surface_number, 0]

    @staticmethod
    def z_intercept(optic, surface_number, Hx, Hy, Px, Py, wavelength):
        """Calculates the z-coordinate of the intercept point on a specific
            surface.

        Args:
            optic: The optic object.
            surface_number: The number of the surface.
            Hx: The normalized x field coordinate.
            Hy: The normalized y field coordinate.
            Px: The normalized x pupil coordinate.
            Py: The normalized y pupil coordinate.
            wavelength: The wavelength of the ray.

        Returns:
            The z-coordinate of the intercept point.

        """
        optic.trace_generic(Hx, Hy, Px, Py, wavelength)
        return optic.surfaces.z[surface_number, 0]

    @staticmethod
    def x_intercept_lcs(optic, surface_number, Hx, Hy, Px, Py, wavelength):
        """Calculates the x-coordinate of the intercept point on a specific
            surface in its lcs, ie wrt to its vertex.

        Args:
            optic: The optic object.
            surface_number: The number of the surface.
            Hx: The normalized x field coordinate.
            Hy: The normalized y field coordinate.
            Px: The normalized x pupil coordinate.
            Py: The normalized y pupil coordinate.
            wavelength: The wavelength of the ray.

        Returns:
            The x-coordinate of the intercept point.

        """
        optic.trace_generic(Hx, Hy, Px, Py, wavelength)
        intercept = optic.surfaces.x[surface_number, 0]
        decenter = optic.surfaces[surface_number].geometry.cs.x
        return intercept - decenter

    @staticmethod
    def y_intercept_lcs(optic, surface_number, Hx, Hy, Px, Py, wavelength):
        """Calculates the y-coordinate of the intercept point on a specific
            surface in its lcs, ie wrt to its vertex.

        Args:
            optic: The optic object.
            surface_number: The number of the surface.
            Hx: The normalized x field coordinate.
            Hy: The normalized y field coordinate.
            Px: The normalized x pupil coordinate.
            Py: The normalized y pupil coordinate.
            wavelength: The wavelength of the ray.

        Returns:
            The y-coordinate of the intercept point.

        """
        optic.trace_generic(Hx, Hy, Px, Py, wavelength)
        intercept = optic.surfaces.y[surface_number, 0]
        decenter = optic.surfaces[surface_number].geometry.cs.y
        return intercept - decenter

    @staticmethod
    def z_intercept_lcs(optic, surface_number, Hx, Hy, Px, Py, wavelength):
        """Calculates the z-coordinate of the intercept point on a specific
            surface in its lcs, ie wrt to its vertex.

        Args:
            optic: The optic object.
            surface_number: The number of the surface.
            Hx: The normalized x field coordinate.
            Hy: The normalized y field coordinate.
            Px: The normalized x pupil coordinate.
            Py: The normalized y pupil coordinate.
            wavelength: The wavelength of the ray.

        Returns:
            The z-coordinate of the intercept point.

        """
        optic.trace_generic(Hx, Hy, Px, Py, wavelength)
        intercept = optic.surfaces.z[surface_number, 0]
        decenter = optic.surfaces[surface_number].geometry.cs.z

        # Preserve a scalar shape without detaching the surface-position gradient.
        if be.is_array_like(decenter):
            decenter = be.reshape(decenter, ())

        return intercept - decenter

    @staticmethod
    def L(optic, surface_number, Hx, Hy, Px, Py, wavelength):
        """Calculates the direction cosine L of the ray on a specific surface.

        Args:
            optic: The optic object.
            surface_number: The number of the surface.
            Hx: The normalized x field coordinate.
            Hy: The normalized y field coordinate.
            Px: The normalized x pupil coordinate.
            Py: The normalized y pupil coordinate.
            wavelength: The wavelength of the ray.

        Returns:
            The direction cosine L of the ray.

        """
        optic.trace_generic(Hx, Hy, Px, Py, wavelength)
        return optic.surfaces.L[surface_number, 0]

    @staticmethod
    def M(optic, surface_number, Hx, Hy, Px, Py, wavelength):
        """Calculates the direction cosine M of the ray on a specific surface.

        Args:
            optic: The optic object.
            surface_number: The number of the surface.
            Hx: The normalized x field coordinate.
            Hy: The normalized y field coordinate.
            Px: The normalized x pupil coordinate.
            Py: The normalized y pupil coordinate.
            wavelength: The wavelength of the ray.

        Returns:
            The direction cosine M of the ray.

        """
        optic.trace_generic(Hx, Hy, Px, Py, wavelength)
        return optic.surfaces.M[surface_number, 0]

    @staticmethod
    def N(optic, surface_number, Hx, Hy, Px, Py, wavelength):
        """Calculates the direction cosine N of the ray on a specific surface.

        Args:
            optic: The optic object.
            surface_number: The number of the surface.
            Hx: The normalized x field coordinate.
            Hy: The normalized y field coordinate.
            Px: The normalized x pupil coordinate.
            Py: The normalized y pupil coordinate.
            wavelength: The wavelength of the ray.

        Returns:
            The direction cosine N of the ray.

        """
        optic.trace_generic(Hx, Hy, Px, Py, wavelength)
        return optic.surfaces.N[surface_number, 0]

    @staticmethod
    def AOI(optic, surface_number, Hx, Hy, Px, Py, wavelength):
        """
        Calculates the real ray angle of incidence in degrees at a specific surface.
        This angle is always positive, and it is the angle between the incident ray and
        the surface normal.

        Args:
            optic: The optic object.
            surface_number: The number of the surface.
            Hx: The normalized x field coordinate.
            Hy: The normalized y field coordinate.
            Px: The normalized x pupil coordinate.
            Py: The normalized y pupil coordinate.
            wavelength: The wavelength of the ray.

        Returns:
            A backend scalar containing the unsigned angle in degrees.
        """

        optic.trace_generic(Hx, Hy, Px, Py, wavelength)

        surface = optic.surfaces[surface_number]
        geometry = surface.geometry

        L_inc = optic.surfaces.L[surface_number - 1, 0]
        M_inc = optic.surfaces.M[surface_number - 1, 0]
        N_inc = optic.surfaces.N[surface_number - 1, 0]

        from optiland.rays import RealRays

        rays_at_surface = RealRays(
            x=optic.surfaces.x[surface_number, 0],
            y=optic.surfaces.y[surface_number, 0],
            z=optic.surfaces.z[surface_number, 0],
            L=L_inc,
            M=M_inc,
            N=N_inc,
            intensity=1.0,  # irrelevant for AOI
            wavelength=wavelength,
        )

        # The recorded rays are global; surface_normal expects the local frame.
        geometry.cs.localize(rays_at_surface)

        # public surface_normal method
        nx, ny, nz = geometry.surface_normal(rays=rays_at_surface)

        return _angle_of_incidence(
            rays_at_surface.L, rays_at_surface.M, rays_at_surface.N, nx, ny, nz
        )

    @staticmethod
    def rms_spot_size(
        optic,
        surface_number,
        Hx,
        Hy,
        num_rays,
        wavelength,
        distribution="hexapolar",
        nan_policy="propagate",
    ):
        """Calculates the root mean square (RMS) spot size on a specific surface.

        The spot is measured along the local x and y axes of the surface. With a
        pupil apodization, each ray is weighted by it. Losses along the system
        (coatings, absorption, apertures) do not change the weights.

        Args:
            optic: The optic object.
            surface_number: The number of the surface.
            Hx: The normalized x field coordinate.
            Hy: The normalized y field coordinate.
            num_rays: The sampling parameter passed to ``optic.trace``. For the
                'hexapolar' distribution this is the number of rings N, so
                ``1 + 3 * N * (N + 1)`` rays are traced (not N rays).
            wavelength: The wavelength of the rays, or 'all' for the spot of all
                wavelengths of the optic together, about the centroid of the
                primary wavelength. Each wavelength counts with its weight.
            distribution: The distribution of the rays. Default is 'hexapolar'.
            nan_policy: How to handle NaN ray intersections, which typically
                arise from total internal reflection or vignetted rays. One
                of "propagate" (default, return NaN if any intersection is
                NaN), "omit" (ignore NaN intersections and compute the RMS
                from the remaining valid rays), or "raise" (raise a
                ValueError if any intersection is NaN).

        Returns:
            The RMS spot size on the specified surface.

        Raises:
            ValueError: If nan_policy is "raise" and a NaN ray intersection
                is encountered, if nan_policy is not a recognized value, or if
                wavelength is 'all' and every wavelength has the weight zero.

        """
        valid_nan_policies = ("propagate", "omit", "raise")
        if nan_policy not in valid_nan_policies:
            raise ValueError(
                f"Invalid nan_policy '{nan_policy}'. Must be one of "
                f"{valid_nan_policies}."
            )

        waves, wave_weights, reference = [wavelength], [1.0], 0
        if wavelength == "all":
            waves = optic.wavelengths.get_wavelengths()
            wave_weights = optic.wavelengths.weights
            reference = optic.wavelengths.primary_index

        xs, ys, launch = [], [], []
        for wave in waves:
            optic.trace(Hx, Hy, wave, num_rays, distribution)
            x, y = _local_spot(optic, surface_number)
            xs.append(x)
            ys.append(y)
            # At the first surface no loss has occurred: apodization alone
            launch.append(optic.surfaces.intensity[0, :])
        weights = None if optic.apodization is None else launch
        rms, has_nan = _pooled_rms_spot(xs, ys, weights, wave_weights, reference)

        if has_nan:
            if nan_policy == "raise":
                raise ValueError(
                    "rms_spot_size encountered a NaN ray intersection on "
                    f"surface {surface_number}. This typically indicates "
                    "total internal reflection or a vignetted ray. Use "
                    "nan_policy='omit' to compute the RMS from valid rays "
                    "only, or leave nan_policy='propagate' (default) to "
                    "return NaN."
                )
            if nan_policy == "propagate":
                return rms * be.nan
        return rms

    @staticmethod
    def OPD_difference(
        optic,
        Hx,
        Hy,
        num_rays,
        wavelength,
        distribution="gaussian_quad",
    ):
        """Calculates the mean optical path difference (OPD) difference for a
            given ray distribution.

        This is the mean of ``|OPD - mean(OPD)|`` over the pupil. For
        'gaussian_quad', both means use the quadrature weights.

        Args:
            optic: The optic object.
            Hx: The normalized x field coordinate.
            Hy: The normalized y field coordinate.
            num_rays: The number of rays to trace.
            wavelength: The wavelength of the rays.
            distribution: The distribution of the rays.
                Default is 'gaussian_quad'.

        Returns:
            The OPD difference for the given ray distribution.

        """
        weights = None

        if distribution == "gaussian_quad":
            distribution = GaussianQuadrature()

            distribution.generate_points(num_rays)
            weights = distribution.weights

        wf = wavefront.Wavefront(
            optic,
            [(Hx, Hy)],
            [wavelength],
            num_rays,
            distribution,
        )
        wavefront_data = wf.get_data((Hx, Hy), wavelength)
        opd = wavefront_data.opd
        if weights is None:
            mean_opd = be.mean(opd)
            weights = 1.0 / len(wf.distribution.x)
        else:
            mean_opd = be.sum(opd * weights) / be.sum(weights)
        delta = be.abs(opd - mean_opd) * weights
        return be.sum(delta)

    @staticmethod
    def clearance(
        optic,
        line_ray_surface_idx,
        line_ray_field_coords,
        line_ray_pupil_coords,
        point_ray_surface_idx,
        point_ray_field_coords,
        point_ray_pupil_coords,
        wavelength,
    ):
        """Computes the signed perpendicular distance in the YZ plane from a
        reference line (Line A) to a reference point (Point B).

        Line A is defined by a ray (RA) traced at field FA, after it leaves
        surface SA. Point B is the intersection of a ray (RB) traced at
        field FB with surface SB.

        This operand is useful for creating clearance or interference constraints,
        particularly in off-axis reflective systems.

        The sign convention follows the direction of propagation of Line A: for
        Line A propagating generally in the +Z direction (N direction cosine >
        0), the signed distance is positive if Point B is on the +Y side of
        Line A. For Line A propagating generally in the -Z direction (N
        direction cosine < 0), the sign convention naturally flips (positive
        indicates Point B is on the -Y side) -- no separate correction should
        be applied for this case.

        Args:
            optic: The optical system model.
            line_ray_surface_idx: The index of the surface (SA) from which
                Line A originates (i.e., ray data is taken *after* this
                surface).
            line_ray_field_coords: A tuple (Hx, Hy) representing the
                normalized field coordinates for the ray defining Line A (FA).
            line_ray_pupil_coords: A tuple (Px, Py) representing the
                normalized pupil coordinates for the ray defining Line A (FA).
            point_ray_surface_idx: The index of the surface (SB) with which
                the ray defining Point B intersects.
            point_ray_field_coords: A tuple (Hx, Hy) representing the
                normalized field coordinates for the ray defining Point B (FB).
            point_ray_pupil_coords: A tuple (Px, Py) representing the
                normalized pupil coordinates for the ray defining Point B (FB).
            wavelength: The wavelength at which to trace the rays.

        Returns:
            float: The signed perpendicular distance in the YZ plane from
                   Line A to Point B. Returns 0.0 if Line A has zero length
                   in the YZ plane (i.e., mA and nA are both zero).
        """
        FA_Hx, FA_Hy = line_ray_field_coords
        FA_Px, FA_Py = line_ray_pupil_coords
        optic.trace_generic(FA_Hx, FA_Hy, FA_Px, FA_Py, wavelength)
        yA = optic.surfaces.y[line_ray_surface_idx, 0]
        zA = optic.surfaces.z[line_ray_surface_idx, 0]
        mA = optic.surfaces.M[line_ray_surface_idx, 0]
        nA = optic.surfaces.N[line_ray_surface_idx, 0]

        FB_Hx, FB_Hy = point_ray_field_coords
        FB_Px, FB_Py = point_ray_pupil_coords
        optic.trace_generic(FB_Hx, FB_Hy, FB_Px, FB_Py, wavelength)
        yB = optic.surfaces.y[point_ray_surface_idx, 0]
        zB = optic.surfaces.z[point_ray_surface_idx, 0]

        denominator = be.sqrt(mA**2 + nA**2)
        epsilon = 1e-9

        if be.abs(denominator) < epsilon:
            d = 0.0
        else:
            numerator = nA * (yB - yA) - mA * (zB - zA)
            d = numerator / denominator
        return d
