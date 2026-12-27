from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland import scatter
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays import RealRays


class TestGetPointLambertian:
    def test_point_within_unit_disk(self):
        for _ in range(1000):
            x, y = scatter.get_point_lambertian()
            assert x**2 + y**2 <= 1

    def test_randomness(self):
        points = [scatter.get_point_lambertian() for _ in range(1000)]
        unique_points = set(points)
        assert len(unique_points) == 1000

    def test_output_type(self):
        x, y = scatter.get_point_lambertian()
        assert isinstance(x, float)
        assert isinstance(y, float)


class TestGetPointGaussian:
    def test_output_type(self):
        x, y = scatter.get_point_gaussian(1)
        assert isinstance(x, float)
        assert isinstance(y, float)

    def test_randomness(self):
        points = [scatter.get_point_gaussian(1) for _ in range(1000)]
        unique_points = set(points)
        assert len(unique_points) == 1000


class TestScatter:
    def test_output_type(self):
        L, M, N, nx, ny, nz = be.random.rand(6)
        s = scatter.scatter(L, M, N, nx, ny, nz, scatter.get_point_lambertian)
        assert isinstance(s, be.ndarray)

    def test_randomness(self):
        L, M, N, nx, ny, nz = be.random.rand(6)
        points = [
            scatter.scatter(L, M, N, nx, ny, nz, scatter.get_point_lambertian)
            for _ in range(1000)
        ]
        unique_points = list(set(tuple(point) for point in points))
        assert len(unique_points) == 1000

    def test_large_L(self):
        nx = 0.1
        ny = 0.3
        nz = be.sqrt(1 - nx**2 - ny**2)
        L = 0.99999
        M = 0.0
        N = be.sqrt(1 - L**2)
        s = scatter.scatter(L, M, N, nx, ny, nz, scatter.get_point_lambertian)
        assert be.isclose(be.linalg.norm(s), 1)

    def test_output_unit_vector(self):
        for _ in range(1000):
            L, M, N, nx, ny, nz = be.random.rand(6)

            mag = be.sqrt(L**2 + M**2 + N**2)
            L /= mag
            M /= mag
            N /= mag

            mag = be.sqrt(nx**2 + ny**2 + nz**2)
            nx /= mag
            ny /= mag
            nz /= mag

            s = scatter.scatter(L, M, N, nx, ny, nz, scatter.get_point_lambertian)
            assert be.isclose(be.linalg.norm(s), 1)


class TestLobeDirection:
    """Where the scattered light is centred at oblique incidence."""

    NORMAL = np.array([0.0, 0.6, 0.8])
    TANGENT = np.array([0.0, 0.8, -0.6])

    def _scatter(self, bsdf, degrees):
        """Scatter many equal rays; return the components of the scattered
        directions along the plane of incidence, across it and along the normal."""
        size = 100000
        angle = np.radians(degrees)
        ray = np.sin(angle) * self.TANGENT + np.cos(angle) * self.NORMAL
        zero, one = np.zeros(size), np.ones(size)
        rays = RealRays(zero, zero, zero, *(c * one for c in ray), one, one)
        out = bsdf.scatter(rays, *self.NORMAL)
        s = np.stack([out.L, out.M, out.N])
        return self.TANGENT @ s, s[0], self.NORMAL @ s

    @pytest.mark.parametrize("degrees", [0, 30, 60, 80])
    def test_lambertian_obeys_the_cosine_law(self, degrees):
        # For a density cos(theta) / pi the direction cosines have mean 0 and
        # variance 1/4 along the surface, and cos(theta)**2 is uniform on (0, 1).
        along, across, cos = self._scatter(scatter.LambertianBSDF(), degrees)
        for component in (along, across):
            assert abs(np.mean(component)) < 0.01  # 6 standard errors
            assert abs(np.var(component) - 1 / 4) < 0.005
        assert abs(np.mean(cos) - 2 / 3) < 0.005
        counts, _ = np.histogram(cos**2, bins=10, range=(0, 1))
        np.testing.assert_allclose(counts / cos.size, 0.1, atol=0.006)

    def test_gaussian_stays_centred_on_the_ray(self):
        sigma = 0.02
        along, across, _ = self._scatter(scatter.GaussianBSDF(sigma), 60)
        assert abs(np.mean(along) - np.sin(np.radians(60))) < 0.001
        assert abs(np.mean(across)) < 0.001
        np.testing.assert_allclose([np.std(along), np.std(across)], sigma, rtol=0.03)


class TestFuncWrapper:
    def test_output_type(self):
        func = scatter.get_point_lambertian
        wrapped_func = scatter.func_wrapper(func)
        assert callable(wrapped_func)

    def test_output(self):
        func = scatter.get_point_lambertian
        wrapped_func = scatter.func_wrapper(func)
        out = wrapped_func()
        assert isinstance(out, tuple)


class TestScatterParallel:
    def test_output_type(self):
        L, M, N, nx, ny, nz = be.random.rand(6, 10)
        s = scatter.scatter_parallel(L, M, N, nx, ny, nz, scatter.get_point_lambertian)
        assert isinstance(s, be.ndarray)

    def test_randomness(self):
        L, M, N, nx, ny, nz = be.random.rand(6, 1000)
        points = scatter.scatter_parallel(
            L,
            M,
            N,
            nx,
            ny,
            nz,
            scatter.get_point_lambertian,
        )
        unique_points = list(set(tuple(point) for point in points))
        assert len(unique_points) == 1000

    def test_output_unit_vector(self):
        L, M, N, nx, ny, nz = be.random.rand(6, 1000)

        mag = be.sqrt(L**2 + M**2 + N**2)
        L /= mag
        M /= mag
        N /= mag

        mag = be.sqrt(nx**2 + ny**2 + nz**2)
        nx /= mag
        ny /= mag
        nz /= mag

        s = scatter.scatter_parallel(L, M, N, nx, ny, nz, scatter.get_point_lambertian)
        assert be.allclose(be.linalg.norm(s, axis=1), 1)


class TestLamberianBSDF:
    def test_output_type(self):
        scatterer = scatter.LambertianBSDF()
        x = be.random.rand(100)
        L, M, N, nx, ny, nz = be.random.rand(6, 100)
        rays = RealRays(x, x, x, L, M, N, x, x)
        s = scatterer.scatter(rays, nx, ny, nz)
        assert isinstance(s, RealRays)

    def test_output_unit_vector(self):
        scatterer = scatter.LambertianBSDF()
        x = be.random.rand(100)
        L, M, N, nx, ny, nz = be.random.rand(6, 100)

        mag = be.sqrt(L**2 + M**2 + N**2)
        L /= mag
        M /= mag
        N /= mag

        mag = be.sqrt(nx**2 + ny**2 + nz**2)
        nx /= mag
        ny /= mag
        nz /= mag

        rays = RealRays(x, x, x, L, M, N, x, x)
        rays_out = scatterer.scatter(rays, nx, ny, nz)

        mag = rays_out.L**2 + rays_out.M**2 + rays_out.N**2
        assert be.allclose(mag, 1)


class TestGaussianBSDF:
    def test_output(self):
        scatterer = scatter.GaussianBSDF(sigma=0.01)
        x = be.random.rand(100)
        L, M, N, nx, ny, nz = be.random.rand(6, 100)

        mag = be.sqrt(L**2 + M**2 + N**2)
        L /= mag
        M /= mag
        N /= mag

        mag = be.sqrt(nx**2 + ny**2 + nz**2)
        nx /= mag
        ny /= mag
        nz /= mag

        rays = RealRays(x, x, x, L, M, N, x, x)
        rays_out = scatterer.scatter(rays, nx, ny, nz)

        mag = rays_out.L**2 + rays_out.M**2 + rays_out.N**2
        assert be.allclose(mag, 1)
        assert isinstance(rays_out, RealRays)


class TestScatterSide:
    """Scattered rays leave to the side the surface refracts or reflects to."""

    # One object for all cases: numba compiles anew for each GaussianBSDF.
    FAINT = scatter.GaussianBSDF(1e-9)

    @staticmethod
    def _trace(radius, bsdf, mirror, folded):
        """Trace one scattering surface, optionally after a fold mirror,
        and return the direction cosines behind it."""
        sign = -1 if folded else 1
        lens = Optic()
        lens.surfaces.add(index=0, thickness=np.inf)
        if folded:
            lens.surfaces.add(index=1, thickness=-50, material="mirror")
        else:
            lens.surfaces.add(index=1, thickness=50)
        lens.surfaces.add(
            index=2,
            radius=radius,
            thickness=-100 * sign if mirror else 100 * sign,
            material="mirror" if mirror else IdealMaterial(1.5),
            is_stop=True,
            bsdf=bsdf,
        )
        lens.surfaces.add(index=3)
        lens.set_aperture("EPD", 20)
        lens.fields.set_type("angle")
        lens.fields.add(y=5)
        lens.wavelengths.add(0.55, is_primary=True)
        lens.trace(0, 1, 0.55, num_rays=6, distribution="hexapolar")
        group = lens.surfaces
        return np.stack([group.L[2], group.M[2], group.N[2]])

    @pytest.mark.parametrize("folded", [False, True])
    @pytest.mark.parametrize("mirror", [False, True])
    @pytest.mark.parametrize("radius", [np.inf, 200.0, -200.0])
    def test_vanishing_scatter_changes_nothing(self, radius, mirror, folded):
        expected = self._trace(radius, None, mirror, folded)
        actual = self._trace(radius, self.FAINT, mirror, folded)
        np.testing.assert_allclose(actual, expected, atol=1e-7)

    @pytest.mark.parametrize("mirror", [False, True])
    @pytest.mark.parametrize("radius", [np.inf, 200.0, -200.0])
    def test_lambertian_stays_on_the_outgoing_side(self, radius, mirror):
        # On average, as the surface is slightly tilted against the axis.
        N = self._trace(radius, scatter.LambertianBSDF(), mirror, False)[2]
        assert np.mean(N) * (-1 if mirror else 1) > 0.4

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_side_does_not_depend_on_the_normal_sign(self, sign):
        ray = np.array([0.1, -0.3, np.sqrt(0.9)])
        normal = sign * np.array([0.2, 0.1, np.sqrt(0.95)])
        for _ in range(200):
            s = scatter.scatter(*ray, *normal, scatter.get_point_lambertian)
            assert np.dot(s, normal) * sign >= 0
