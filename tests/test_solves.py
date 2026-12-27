from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.geometries import StandardGeometry
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.optimization.operand.ray import RayOperand
from optiland.physical_apertures import RadialAperture
from optiland.rays import RealRays
from optiland.samples.objectives import CookeTriplet, DoubleGauss
from optiland.solves import (
    BaseSolve,
    ChiefRayAngleCurvatureSolve,
    ChiefRayHeightThicknessSolve,
    CurvatureSolve,
    MarginalRayAngleCurvatureSolve,
    MarginalRayHeightThicknessSolve,
    QuickFocusSolve,
    SolveFactory,
    SolveManager,
    ThicknessSolve,
)

from .utils import assert_allclose


class TestMarginalRayHeightThicknessSolve:
    def test_marginal_ray_height_solve_constructor(self, set_test_backend):
        optic = CookeTriplet()
        surface_idx = 7
        height = 0.5

        solve = MarginalRayHeightThicknessSolve(optic, surface_idx, height)

        assert solve.optic == optic
        assert solve.surface_idx == surface_idx
        assert solve.height == height
        assert isinstance(solve, ThicknessSolve)

    def test_marginal_ray_height_solve_apply(self, set_test_backend):
        optic = CookeTriplet()
        surface_idx = 7
        height = 0.5

        # Paraxial trace
        ya, ua = optic.paraxial.marginal_ray()

        # Incident slope is ua[surface_idx-1] (or ua[0] if surface_idx=0)
        u_incident = ua[0] if surface_idx == 0 else ua[surface_idx - 1]

        offset = (height - ya[surface_idx]) / u_incident

        surf = optic.surfaces[surface_idx]
        z_orig = be.copy(surf.geometry.cs.z)

        solve = MarginalRayHeightThicknessSolve(optic, surface_idx, height)
        solve.apply()

        # Check that surface has been shifted
        assert_allclose(surf.geometry.cs.z, z_orig + offset)

        # Check that marginal ray height is correct on surface
        ya, ua = optic.paraxial.marginal_ray()
        assert_allclose(ya[surface_idx], height)

    def test_to_dict(self, set_test_backend):
        optic = CookeTriplet()
        surface_idx = 7
        height = 0.5

        solve = MarginalRayHeightThicknessSolve(optic, surface_idx, height)
        data = solve.to_dict()

        assert data["type"] == "MarginalRayHeightThicknessSolve"
        assert data["surface_idx"] == surface_idx
        assert data["height"] == height

    def test_from_dict(self, set_test_backend):
        optic = CookeTriplet()
        data = {
            "type": "MarginalRayHeightThicknessSolve",
            "surface_idx": 7,
            "height": 0.5,
        }

        solve = BaseSolve.from_dict(optic, data)

        assert solve.surface_idx == data["surface_idx"]
        assert solve.height == data["height"]
        assert isinstance(solve, MarginalRayHeightThicknessSolve)


class TestChiefRayHeightThicknessSolve:
    def test_chief_ray_height_solve_constructor(self, set_test_backend):
        optic = CookeTriplet()
        surface_idx = 7
        height = 0.2

        solve = ChiefRayHeightThicknessSolve(optic, surface_idx, height)

        assert solve.optic == optic
        assert solve.surface_idx == surface_idx
        assert solve.height == height
        assert isinstance(solve, ThicknessSolve)

    def test_chief_ray_height_solve_apply(self, set_test_backend):
        optic = CookeTriplet()
        surface_idx = 7
        height = 0.2

        yc, uc = optic.paraxial.chief_ray()

        # Incident slope
        u_incident = uc[0] if surface_idx == 0 else uc[surface_idx - 1]

        if be.abs(u_incident - 0.0) < 1e-6:
            pytest.skip(
                "Chief ray slope is zero at the specified surface, cannot apply solve."
            )

        offset = (height - yc[surface_idx]) / u_incident
        surf = optic.surfaces[surface_idx]
        z_orig = be.copy(surf.geometry.cs.z)

        solve = ChiefRayHeightThicknessSolve(optic, surface_idx, height)
        solve.apply()

        # Check that surface has been shifted
        assert_allclose(surf.geometry.cs.z, z_orig + offset, atol=1e-7)

        # Check that chief ray height is correct on surface
        yc_new, _ = optic.paraxial.chief_ray()
        assert_allclose(yc_new[surface_idx], height, atol=1e-7)


class TestMarginalRayAngleCurvatureSolve:
    def test_constructor(self, set_test_backend):
        optic = CookeTriplet()
        surface_idx = 3
        angle = -0.05

        solve = MarginalRayAngleCurvatureSolve(optic, surface_idx, angle)

        assert solve.optic == optic
        assert solve.surface_idx == surface_idx
        assert solve.angle == angle
        assert isinstance(solve, CurvatureSolve)

    def test_apply(self, set_test_backend):
        optic = CookeTriplet()
        # Choose a curved surface, e.g., surface 1 (first lens front)
        surface_idx = 1
        target_angle = -0.1

        # Initial state
        y, u = optic.paraxial.marginal_ray()

        # Target angle is the EXIT slope u[surface_idx] (slope after surface_idx)
        # u[i] output from paraxial trace corresponds to slope AFTER surface i.
        # u[surface_idx] is the slope we modified.
        if surface_idx < len(u):
            a = be.to_numpy(u[surface_idx])
            b = be.to_numpy(target_angle)
            assert not np.isclose(a, b, atol=1e-4)

        # Apply solve
        solve = MarginalRayAngleCurvatureSolve(optic, surface_idx, target_angle)
        solve.apply()

        # Re-trace and verify
        y_new, u_new = optic.paraxial.marginal_ray()

        if surface_idx < len(u_new):
            assert_allclose(u_new[surface_idx], target_angle, atol=1e-4)

    def test_apply_converts_plane_surface(self, set_test_backend):
        lens = Optic()
        lens.surfaces.add(index=0, thickness=np.inf)
        lens.surfaces.add(
            index=1, thickness=7, radius=20.0, is_stop=True, material="N-SF11"
        )
        lens.surfaces.add(index=2, thickness=23.0, radius=np.inf)
        lens.surfaces.add(index=3)
        lens.set_aperture(aperture_type="EPD", value=20)
        lens.fields.set_type(field_type="angle")
        lens.fields.add(y=0)
        lens.wavelengths.add(value=0.55, is_primary=True)

        lens.solves.add("marginal_ray_angle", surface_idx=2, angle=-0.1)

        surface = lens.surfaces[2]
        assert surface.geometry.__class__.__name__ == "StandardGeometry"
        assert be.isfinite(be.array(surface.geometry.radius))

        _, u = lens.paraxial.marginal_ray()
        assert_allclose(u[2], -0.1, atol=1e-4)


class TestChiefRayAngleCurvatureSolve:
    def test_constructor(self, set_test_backend):
        optic = CookeTriplet()
        surface_idx = 3
        angle = -0.05

        solve = ChiefRayAngleCurvatureSolve(optic, surface_idx, angle)

        assert solve.optic == optic
        assert solve.surface_idx == surface_idx
        assert solve.angle == angle
        assert isinstance(solve, CurvatureSolve)

    def test_apply(self, set_test_backend):
        optic = CookeTriplet()
        # Choose a surface
        surface_idx = 2
        target_angle = 0.4

        # Initial state
        y, u = optic.paraxial.chief_ray()

        if surface_idx < len(u):
            a = be.to_numpy(u[surface_idx])
            b = be.to_numpy(target_angle)
            assert not np.isclose(a, b, atol=1e-4)

        # Apply solve
        solve = ChiefRayAngleCurvatureSolve(optic, surface_idx, target_angle)
        solve.apply()

        # Re-trace and verify
        y_new, u_new = optic.paraxial.chief_ray()

        if surface_idx < len(u_new):
            assert_allclose(u_new[surface_idx], target_angle, atol=1e-4)


def _two_mirror_telescope(**secondary):
    """A telescope whose stop is the primary: R1 = -200, 50 to the secondary."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1, radius=-200, thickness=-50, material="mirror", is_stop=True
    )
    secondary = {"radius": -100, **secondary}
    lens.surfaces.add(index=2, thickness=60, material="mirror", **secondary)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 20)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=2)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


class TestAngleCurvatureSolveOnAMirror:
    @pytest.mark.parametrize("angle, radius", [(-0.05, -200.0), (-0.2, 100.0)])
    def test_marginal_ray(self, set_test_backend, angle, radius):
        """u' = -u - 2yc by hand: y = 10 - 50 * 0.1 = 5 and u = 0.1."""
        lens = _two_mirror_telescope()
        lens.solves.add("marginal_ray_angle", 2, angle)
        assert_allclose(lens.surfaces[2].geometry.radius, radius, rtol=1e-9)
        assert_allclose(lens.paraxial.marginal_ray()[1][2], angle, atol=1e-9)

    def test_chief_ray(self, set_test_backend):
        """The primary only turns the chief ray: u = -tan(2 deg), y = -50 u."""
        lens = _two_mirror_telescope()
        lens.solves.add("chief_ray_angle", 2, -0.05)
        slope = np.tan(np.radians(2.0))
        radius = 2 * 50 * slope / (slope + 0.05)
        assert_allclose(lens.surfaces[2].geometry.radius, radius, rtol=1e-3)
        assert_allclose(lens.paraxial.chief_ray()[1][2], -0.05, atol=1e-5)

    def test_mirror_that_faces_the_other_way(self, set_test_backend):
        """Turned by 180 degrees, the same mirror has the opposite radius."""
        lens = _two_mirror_telescope(radius=100, rx=np.pi)
        lens.solves.add("marginal_ray_angle", 2, -0.05)
        assert_allclose(lens.surfaces[2].geometry.radius, 200.0, rtol=1e-9)
        assert_allclose(lens.paraxial.marginal_ray()[1][2], -0.05, atol=1e-9)

    def test_lens_behind_a_mirror(self, set_test_backend):
        """Refraction keeps its own equation after a reflection."""
        lens = _two_mirror_telescope(radius=be.inf)
        lens.surfaces.add(index=3, thickness=5, material=IdealMaterial(1.5))
        lens.solves.add("marginal_ray_angle", 3, -0.02)
        assert_allclose(lens.paraxial.marginal_ray()[1][3], -0.02, atol=1e-9)

    def test_ideal_mirror_keeps_its_plane(self, set_test_backend):
        """The focal length sets the slope here, so there is no curvature to solve."""
        lens = Optic()
        lens.surfaces.add(index=0, thickness=be.inf)
        lens.surfaces.add(
            index=1,
            surface_type="paraxial",
            f=100,
            material="mirror",
            thickness=-50,
            is_stop=True,
        )
        lens.surfaces.add(index=2)
        lens.set_aperture("EPD", 20)
        lens.fields.set_type("angle")
        lens.fields.add(y=0)
        lens.wavelengths.add(0.55, is_primary=True)
        geometry = lens.surfaces[1].geometry
        lens.solves.add("marginal_ray_angle", 1, -0.05)
        assert lens.surfaces[1].geometry is geometry


@pytest.mark.parametrize("ray", ["marginal", "chief"])
@pytest.mark.parametrize(
    "surface_type, coefficients",
    [("even_asphere", [1e-3]), ("polynomial", [[0.0, 0.0, 1e-3]])],
)
def test_angle_solve_allows_for_the_second_order_term(
    set_test_backend, surface_type, coefficients, ray
):
    """The curvature 2 C of the y^2 term is part of the solved curvature, so the
    base conic gets the rest."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, thickness=10, is_stop=True)
    lens.surfaces.add(
        index=2,
        thickness=50,
        surface_type=surface_type,
        radius=90.0,
        coefficients=coefficients,
        material=IdealMaterial(1.5),
    )
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=10)
    lens.fields.set_type("angle")
    lens.fields.add(y=20)
    lens.wavelengths.add(value=0.55, is_primary=True)

    lens.solves.add(f"{ray}_ray_angle", surface_idx=2, angle=-0.05)

    # n' u' = n u - y (n' - n) c, with y = 5, u = 0 for the marginal ray and
    # y = 10 u, u = tan(20 deg) for the chief ray through the stop.
    slope = 0.0 if ray == "marginal" else np.tan(np.radians(20))
    height = 5.0 if ray == "marginal" else 10 * slope
    curvature = (slope + 1.5 * 0.05) / (0.5 * height)
    radius = lens.surfaces[2].geometry.radius
    assert_allclose(be.ravel(radius), [1 / (curvature - 2e-3)], atol=2e-3)
    _, u = getattr(lens.paraxial, f"{ray}_ray")()
    assert_allclose(u[2], [-0.05], atol=2e-5)


@pytest.mark.parametrize("ray", ["marginal", "chief"])
def test_angle_solve_on_a_biconic_surface_sets_the_y_radius(set_test_backend, ray):
    """The paraxial rays travel in the y-z plane, so the solve must bend that
    profile of the surface and leave the x profile alone."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, thickness=10, is_stop=True)
    lens.surfaces.add(
        index=2,
        thickness=50,
        surface_type="biconic",
        radius_x=70.0,
        radius_y=90.0,
        material=IdealMaterial(1.5),
    )
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=10)
    lens.fields.set_type("angle")
    lens.fields.add(y=20)
    lens.wavelengths.add(value=0.55, is_primary=True)

    lens.solves.add(f"{ray}_ray_angle", surface_idx=2, angle=-0.05)

    # n' u' = n u - y (n' - n) / R, with y = 5, u = 0 for the marginal ray and
    # y = 10 u, u = tan(20 deg) for the chief ray through the stop.
    slope = 0.0 if ray == "marginal" else np.tan(np.radians(20))
    height = 5.0 if ray == "marginal" else 10 * slope
    radius_y = 0.5 * height / (slope + 1.5 * 0.05)
    geometry = lens.surfaces[2].geometry
    assert_allclose(be.ravel(geometry.Ry), [radius_y], atol=1e-3)
    assert_allclose(geometry.Rx, 70.0)
    _, u = getattr(lens.paraxial, f"{ray}_ray")()
    assert_allclose(u[2], [-0.05], atol=2e-5)


class TestAngleCurvatureSolveOnATurnedLensSurface:
    """A surface turned by 180 degrees needs the opposite radius for the same power."""

    @staticmethod
    def _glass_surface(rx: float) -> Optic:
        """A stop, and 50 mm behind it a surface of a glass with index 1.5."""
        lens = Optic()
        lens.surfaces.add(index=0, thickness=be.inf)
        lens.surfaces.add(index=1, thickness=50, is_stop=True)
        lens.surfaces.add(
            index=2, radius=500, rx=rx, thickness=40, material=IdealMaterial(1.5)
        )
        lens.surfaces.add(index=3)
        lens.set_aperture("EPD", 20)
        lens.fields.set_type("angle")
        lens.fields.add(y=2)
        lens.wavelengths.add(0.55, is_primary=True)
        return lens

    @pytest.mark.parametrize("rx, sign", [(0.0, 1.0), (np.pi, -1.0)])
    def test_marginal_ray(self, set_test_backend, rx, sign):
        """1.5 u' = -10 * 0.5 / R by hand, so u' = -0.05 needs R = 200 / 3."""
        lens = self._glass_surface(rx)
        lens.solves.add("marginal_ray_angle", 2, -0.05)
        assert_allclose(lens.surfaces[2].geometry.radius, sign * 200 / 3, rtol=1e-9)
        lens.trace_generic(0, 0, 0, 1e-3, 0.55)
        slope = lens.surfaces.M[2, 0] / lens.surfaces.N[2, 0]
        assert_allclose(slope, -0.05e-3, rtol=1e-5)

    @pytest.mark.parametrize("rx, sign", [(0.0, 1.0), (np.pi, -1.0)])
    def test_chief_ray(self, set_test_backend, rx, sign):
        """The surface collimates the chief ray if its focal length is 50 mm."""
        lens = self._glass_surface(rx)
        lens.solves.add("chief_ray_angle", 2, 0.0)
        assert_allclose(lens.surfaces[2].geometry.radius, sign * 25, rtol=1e-3)
        assert_allclose(lens.paraxial.chief_ray()[1][2], 0.0, atol=1e-5)


class TestQuickfocusSolve:
    def test_quick_focus_solve_constructor(self, set_test_backend):
        optic = CookeTriplet()
        optic.surfaces[-1].geometry.cs.z = optic.surfaces[-1].geometry.cs.z - be.array(
            10
        )
        solve = QuickFocusSolve(optic)
        assert solve.optic == optic

    def test_quick_focus_solve_apply(self, set_test_backend):
        optic = CookeTriplet()
        optic.surfaces[-1].geometry.cs.z = optic.surfaces[-1].geometry.cs.z - be.array(
            10
        )
        thickness = 42.21812063592369
        solve = QuickFocusSolve(optic)
        solve.apply()

        pos2 = optic.surfaces.positions[-1][0]
        pos1 = optic.surfaces.positions[-2][0]

        assert_allclose(pos2 - pos1, thickness, rtol=1e-3)

    @pytest.mark.parametrize("Hy", [0.0, 1.0])
    @pytest.mark.parametrize("decenter", [0.0, 1e-6, 0.05])
    @pytest.mark.parametrize(
        ("lens", "element"), [(DoubleGauss, (1, 2)), (CookeTriplet, (3, 4))]
    )
    def test_quick_focus_is_the_minimum_rms_spot(
        self, set_test_backend, lens, element, decenter, Hy
    ):
        """The squared RMS spot size is a parabola in z; three planes give its vertex."""
        optic = lens()
        for index in element:
            optic.surfaces[index].geometry.cs.x = be.array(decenter)
            optic.surfaces[index].geometry.cs.y = be.array(decenter)
        wavelength = optic.primary_wavelength
        image = optic.surfaces[-1].geometry.cs
        start, step = image.z, 0.5

        squares = []
        for offset in (-step, 0.0, step):
            image.z = start + offset
            rms = RayOperand.rms_spot_size(optic, -1, 0, Hy, 5, wavelength)
            squares.append(rms**2)
        left, middle, right = squares
        vertex = step * (left - right) / (2 * (left - 2 * middle + right))

        image.z = start
        focus = QuickFocusSolve(optic).optimal_focus_distance(
            Hy=Hy, wavelength=wavelength
        )
        assert_allclose(focus - start, vertex, rtol=0, atol=1e-9)

    def test_quick_focus_ignores_rays_that_miss_the_image(
        self, set_test_backend, monkeypatch
    ):
        """A ray without a position does not count, even if its slope is known."""
        optic = CookeTriplet()
        rays = optic.trace(0, 1, 0.55, 5, "hexapolar")
        columns = [be.to_numpy(getattr(rays, name)) for name in "xyzLMNiw"]
        missed = [column.copy() for column in columns]
        for position in missed[:3]:
            position[-9:] = np.nan
        focus = []
        for values in ([column[:-9] for column in columns], missed):
            traced = RealRays(*(be.array(column) for column in values))
            monkeypatch.setattr(optic, "trace", lambda traced=traced, **_: traced)
            focus.append(QuickFocusSolve(optic).optimal_focus_distance())
        assert_allclose(focus[0], focus[1], rtol=0, atol=1e-12)

    def test_quick_focus_ignores_rays_that_an_aperture_blocks(self, set_test_backend):
        """A blocked ray keeps its position, but it is not part of the spot."""
        optic = CookeTriplet()
        optic.surfaces[1].aperture = RadialAperture(r_max=4.0)
        rays = optic.trace(0, 0, 0.55, 5, "hexapolar")
        x, y, L, M, N, i = (be.to_numpy(getattr(rays, name)) for name in "xyLMNi")
        assert 0 < np.count_nonzero(i > 0) < i.size

        offsets = np.array([-0.5, 0.0, 0.5])
        lit = i > 0
        squares = [
            np.var((x + dz * L / N)[lit]) + np.var((y + dz * M / N)[lit])
            for dz in offsets
        ]
        a, b, _ = np.polyfit(offsets, squares, 2)
        expected = optic.surfaces[-1].geometry.cs.z - b / (2 * a)
        focus = QuickFocusSolve(optic).optimal_focus_distance()
        assert_allclose(focus, expected, rtol=0, atol=1e-9)

    def test_quick_focus_when_an_aperture_blocks_every_ray(self, set_test_backend):
        """The focus stays finite, so the image plane is not lost."""
        optic = CookeTriplet()
        expected = QuickFocusSolve(optic).optimal_focus_distance()
        optic.surfaces[1].aperture = RadialAperture(r_max=100.0, r_min=99.0)
        focus = QuickFocusSolve(optic).optimal_focus_distance()
        assert_allclose(focus, expected, rtol=0, atol=1e-12)

    def test_quick_focus_does_not_depend_on_the_image_curvature(self, set_test_backend):
        """The rays end at different z on a curved image, but are the same lines."""
        focus = []
        for radius in (be.inf, -30.0):
            optic = CookeTriplet()
            optic.surfaces[-1].geometry = StandardGeometry(
                optic.surfaces[-1].geometry.cs, radius=radius
            )
            focus.append(QuickFocusSolve(optic).optimal_focus_distance(Hy=1.0))
        assert_allclose(focus[0], focus[1], rtol=0, atol=1e-9)

    @pytest.mark.parametrize("decenter", [0.0, 0.01])
    @pytest.mark.parametrize("point_source", [True, False])
    def test_quick_focus_of_a_collimated_output_keeps_the_image(
        self, set_test_backend, point_source, decenter
    ):
        """The spot size is the same at every z, so the image plane stays."""
        n, radius = 1.5, 20.0
        optic = Optic()
        if point_source:
            # A hyperboloid with k = -n**2 collimates its focus exactly. The
            # source moves with it, or the output would not stay collimated.
            optic.surfaces.add(index=0, thickness=radius / (n - 1))
            shape = {"radius": radius, "conic": -(n**2)}
            optic.set_aperture("objectNA", 0.2)
            optic.fields.set_type("object_height")
        else:
            optic.surfaces.add(index=0, thickness=be.inf)
            shape = {}
            optic.set_aperture("EPD", 10.0)
            # Off axis, every ray has the same slope, but it is not zero.
            optic.fields.set_type("angle")
            optic.fields.add(y=20.0)
        optic.surfaces.add(
            index=1, thickness=30.0, material=IdealMaterial(n), is_stop=True, **shape
        )
        optic.surfaces.add(index=2)
        optic.fields.add(y=0.0)
        optic.wavelengths.add(value=0.55, is_primary=True)
        for surface in optic.surfaces:
            surface.geometry.cs.y = be.array(decenter)

        before = float(optic.surfaces[-1].geometry.cs.z)
        solve = QuickFocusSolve(optic)
        assert float(solve.optimal_focus_distance(Hy=1.0)) == before
        solve.apply()
        assert float(optic.surfaces[-1].geometry.cs.z) == before

    def test_from_dict(self, set_test_backend):
        solve = BaseSolve.from_dict(CookeTriplet(), {"type": "QuickFocusSolve"})
        assert isinstance(solve, QuickFocusSolve)

    def test_optic_round_trip(self, set_test_backend):
        optic = CookeTriplet()
        optic.solves.add("quick_focus")
        z_image = be.copy(optic.surfaces[-1].geometry.cs.z)

        loaded = Optic.from_dict(optic.to_dict())

        assert len(loaded.solves) == 1
        assert isinstance(loaded.solves.solves[0], QuickFocusSolve)
        assert loaded.solves.solves[0].optic is loaded
        loaded.updater.update()
        assert_allclose(loaded.surfaces[-1].geometry.cs.z, z_image)


class TestSolveFactory:
    def test_create_solve(self, set_test_backend):
        optic = CookeTriplet()
        solve = SolveFactory.create_solve(optic, "marginal_ray_height", 7, 0.5)
        assert isinstance(solve, MarginalRayHeightThicknessSolve)

        solve = SolveFactory.create_solve(optic, "chief_ray_height", 6, 0.5)
        assert isinstance(solve, ChiefRayHeightThicknessSolve)

        solve = SolveFactory.create_solve(optic, "marginal_ray_angle", 2, 0.1)
        assert isinstance(solve, MarginalRayAngleCurvatureSolve)

        solve = SolveFactory.create_solve(optic, "chief_ray_angle", 2, 0.1)
        assert isinstance(solve, ChiefRayAngleCurvatureSolve)

    def test_create_solve_new_names(self, set_test_backend):
        optic = CookeTriplet()
        solve = SolveFactory.create_solve(
            optic, "marginal_ray_height_thickness", 7, 0.5
        )
        assert isinstance(solve, MarginalRayHeightThicknessSolve)

        solve = SolveFactory.create_solve(optic, "chief_ray_height_thickness", 6, 0.5)
        assert isinstance(solve, ChiefRayHeightThicknessSolve)

        solve = SolveFactory.create_solve(optic, "marginal_ray_angle_curvature", 2, 0.1)
        assert isinstance(solve, MarginalRayAngleCurvatureSolve)

        solve = SolveFactory.create_solve(optic, "chief_ray_angle_curvature", 2, 0.1)
        assert isinstance(solve, ChiefRayAngleCurvatureSolve)

    def test_create_solve_invalid_solve_type(self, set_test_backend):
        optic = CookeTriplet()
        with pytest.raises(ValueError):
            SolveFactory.create_solve(optic, "invalid", 7, 0.5)


class TestSolveManager:
    def test_solve_manager_basics(self, set_test_backend):
        optic = CookeTriplet()
        manager = SolveManager(optic)
        assert len(manager) == 0

        manager.add("marginal_ray_height", 7, 0.5)
        assert len(manager) == 1
        assert isinstance(manager.solves[0], MarginalRayHeightThicknessSolve)

        manager.clear()
        assert len(manager) == 0


@pytest.mark.parametrize(
    "solve_args",
    [
        ("quick_focus",),
        ("marginal_ray_height", 7, 0.5),
        ("chief_ray_height", 6, 0.5),
    ],
    ids=["quick_focus", "marginal_ray_height", "chief_ray_height"],
)
def test_set_thickness_keeps_solved_positions(set_test_backend, solve_args):
    """A solve stores the gap it moved, so set_thickness does not undo it."""
    optic = CookeTriplet()
    # Start 1 mm out of focus, so that every solve has to move the image.
    last = len(optic.surfaces) - 2
    optic.updater.set_thickness(float(optic.surfaces[last].thickness) + 1.0, last)
    optic.solves.add(*solve_args)
    solved = be.to_numpy(optic.surfaces.positions).ravel().copy()

    for index in range(1, len(optic.surfaces) - 1):
        stored = be.to_numpy(be.array(optic.surfaces[index].thickness)).ravel()[0]
        real = be.to_numpy(optic.surfaces.get_thickness(index)).ravel()[0]
        assert_allclose(stored, real, atol=1e-10)

    # Setting a thickness to the value it already has must move nothing.
    optic.solves.clear()
    value = be.to_numpy(be.array(optic.surfaces[1].thickness)).ravel()[0]
    optic.updater.set_thickness(float(value), 1)

    after = be.to_numpy(optic.surfaces.positions).ravel()
    assert_allclose(after[1:], solved[1:], atol=1e-10)


def _air_spaced_system(aperture, surfaces, stop):
    """An object at infinity, a 10 degree field, and the given surfaces."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    for index, kwargs in enumerate(surfaces, start=1):
        lens.surfaces.add(index=index, is_stop=index == stop, **kwargs)
    lens.surfaces.add(index=len(surfaces) + 1)
    lens.set_aperture(*aperture)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=10)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


class TestSolveThatChangesItsOwnRay:
    """The solved surface moves the stop or changes the entrance pupil.

    The expected values are the closed solutions for thin lenses.
    """

    @staticmethod
    def _gap(lens, index):
        return be.to_numpy(lens.surfaces.get_thickness(index)).ravel()[0]

    @pytest.mark.parametrize("height", [-2.0, -2.5, -4.0])
    def test_chief_ray_height_in_front_of_the_stop(self, set_test_backend, height):
        f, to_stop, u = 50.0, 8.0, np.tan(np.radians(10.0))
        lens = _air_spaced_system(
            ("EPD", 4),
            [
                {"surface_type": "paraxial", "f": f, "thickness": 5},
                {"thickness": to_stop},
                {"thickness": 40},
            ],
            stop=3,
        )
        lens.solves.add("chief_ray_height", 2, height)
        # y = -u' s with u' = u / (1 - (t + s) / f)
        gap = f * (1 + u * to_stop / height) - to_stop
        for _ in range(3):  # an update must not move the surface again
            assert_allclose(self._gap(lens, 1), gap, rtol=1e-7)
            assert_allclose(self._gap(lens, 2), to_stop, rtol=1e-7)
            lens.updater.update()

    def test_marginal_ray_height_with_image_space_f_number(self, set_test_backend):
        f1, f2, f_number, height = 60.0, 40.0, 5.0, 2.2
        lens = _air_spaced_system(
            ("imageFNO", f_number),
            [
                {"surface_type": "paraxial", "f": f1, "thickness": 10},
                {"surface_type": "paraxial", "f": f2, "thickness": 20},
            ],
            stop=1,
        )
        lens.solves.add("marginal_ray_height", 2, height)
        # y = EPD / 2 (1 - t / f1) with EPD = f1 f2 / (f1 + f2 - t) / F#
        q = 2 * f_number * height / f2
        gap = (f1 - q * (f1 + f2)) / (1 - q)
        for _ in range(3):
            assert_allclose(self._gap(lens, 1), gap, rtol=1e-7)
            lens.updater.update()

    def test_marginal_ray_angle_with_image_space_f_number(self, set_test_backend):
        n, d, t, f, f_number, angle = 1.5, 3.0, 10.0, 40.0, 5.0, -0.02
        lens = _air_spaced_system(
            ("imageFNO", f_number),
            [
                {"radius": 60, "thickness": d, "material": IdealMaterial(n)},
                {"thickness": t},
                {"surface_type": "paraxial", "f": f, "thickness": 20},
            ],
            stop=1,
        )
        lens.solves.add("marginal_ray_angle", 1, angle)
        # u = -EPD / 2 phi / n with 1 / (EPD F#) = phi + psi - phi psi (d / n + t)
        q = -2 * f_number * n * angle
        power = q / f / (1 - q * (1 - (d / n + t) / f))
        for _ in range(3):
            assert_allclose(
                lens.surfaces[1].geometry.radius, (n - 1) / power, rtol=1e-7
            )
            lens.updater.update()

    def test_height_that_no_thickness_gives(self, set_test_backend):
        """The stop size fixes the height at the stop, wherever the stop is."""
        lens = CookeTriplet()
        lens.set_aperture("float_by_stop_size", 4)
        before = be.to_numpy(lens.surfaces.positions).copy()
        with pytest.warns(UserWarning, match="found no thickness"):
            lens.solves.add("marginal_ray_height", 4, 1.0)
        assert_allclose(lens.surfaces.positions, before, atol=0)

    def test_angle_that_no_curvature_gives(self, set_test_backend):
        """The F-number fixes the slope behind the last lens surface."""
        lens = CookeTriplet()
        lens.set_aperture("imageFNO", 5)
        radius = lens.surfaces[6].geometry.radius
        with pytest.warns(UserWarning, match="found no curvature"):
            lens.solves.add("marginal_ray_angle", 6, -0.2)
        assert_allclose(lens.surfaces[6].geometry.radius, radius, rtol=1e-12)
