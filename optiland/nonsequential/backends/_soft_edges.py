"""Soft edges: gradients for light that a moving edge lets through or blocks.

Whether a ray hits a stop or passes it is a yes-or-no choice, so the derivative
of one ray's flux with respect to the edge is zero, although the total over all
rays changes. Here an edge has a width instead. Within it, a ray hits the
surface with a probability that rises from 0 to 1 across the edge. The choice is
drawn from detached values and the flux carries the attached probability divided
by its own value: a factor of exactly 1 with the right derivative. The gradient
is that of the scene with the blurred edges, for any number of surfaces before
and after the edge. The forward result is that of the same blurred scene.

The probability is ``sin(pi x / 2)**2`` with x from 0 to 1 across the edge. It is
symmetric about the edge, so a uniform beam sees no change in the area of an
opening to first order in the width. Of the usual ramps it is the one whose
derivative has a finite variance under this sampling.

Kramer Harrison, 2026
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.nonsequential._utils import as_float, is_tensor
from optiland.nonsequential.components.geometry.analytic.annulus import (
    AnnularPlaneGeometry,
)
from optiland.nonsequential.components.geometry.analytic.plane import (
    FinitePlaneGeometry,
)
from optiland.nonsequential.rng import EventSlot

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland.nonsequential.backends._trace_phases import BounceHits
    from optiland.nonsequential.components.base import BaseComponent
    from optiland.nonsequential.components.geometry.base import ComponentGeometry
    from optiland.nonsequential.ir.scene_ir import SceneIR
    from optiland.nonsequential.ray_bundle import NSQRayBundle
    from optiland.nonsequential.rng import NSQRng

# Keeps the ratio of the attached to the detached probability finite.
_MIN_PROBABILITY = 1e-12


def _half_sizes(geometry: ComponentGeometry) -> tuple[Any, ...] | None:
    """Distances from the axis to the edges, or None without a usable edge."""
    if isinstance(geometry, AnnularPlaneGeometry):
        return geometry.inner_radius, geometry.outer_radius
    radius = getattr(geometry, "aperture_radius", None)
    if radius is not None:
        return (radius,)
    if isinstance(geometry, FinitePlaneGeometry):
        return geometry.width / 2.0, geometry.height / 2.0
    return None


def _inside_distance(geometry: ComponentGeometry, x: Any, y: Any) -> Any:
    """Distance from a point of the surface to its nearest edge, seen along z.

    Args:
        geometry: The surface's own geometry.
        x: Local x coordinates, shape (N,).
        y: Local y coordinates, shape (N,).

    Returns:
        Signed distance [mm], positive on the surface.
    """
    sizes = _half_sizes(geometry)
    if isinstance(geometry, FinitePlaneGeometry) and len(sizes) == 2:
        return be.minimum(sizes[0] - be.abs(x), sizes[1] - be.abs(y))
    # The square root has no derivative on the axis, which is far from an edge.
    r2 = x**2 + y**2
    r = be.where(r2 > 0.0, r2, be.ones_like(r2)) ** 0.5
    r = be.where(r2 > 0.0, r, be.zeros_like(r))
    if len(sizes) == 2:
        return be.minimum(r - sizes[0], sizes[1] - r)
    return sizes[0] - r


def _widened(geometry: ComponentGeometry, margin: float) -> ComponentGeometry:
    """A copy of ``geometry`` that reaches ``margin`` past each of its edges."""
    wide = copy.copy(geometry)
    if isinstance(geometry, AnnularPlaneGeometry):
        wide.inner_radius = max(as_float(geometry.inner_radius) - margin, 0.0)
        wide.outer_radius = as_float(geometry.outer_radius) + margin
    elif getattr(geometry, "aperture_radius", None) is not None:
        wide.aperture_radius = as_float(geometry.aperture_radius) + margin
    else:
        wide.width = as_float(geometry.width) + 2.0 * margin
        wide.height = as_float(geometry.height) + 2.0 * margin
    return wide


def _detach(value: Any) -> Any:
    return value.detach() if is_tensor(value) else value


@dataclass
class _EdgeDraw:
    """What was drawn at one surface's edge in one bounce.

    Attributes:
        index: Component index.
        t: Distance to the surface [mm], shape (N,).
        in_edge: Rays that meet the edge, shape (N,).
        taken: Rays that hit the surface there, shape (N,).
        weight: Flux factor of either choice, shape (N,).
    """

    index: int
    t: np.ndarray
    in_edge: np.ndarray
    taken: np.ndarray
    weight: Any


class SoftEdges:
    """The soft edges of a scene's open surfaces, for one trace.

    Attributes:
        width: Width of the edges [mm].
    """

    def __init__(self, width: float, components: dict[int, BaseComponent]) -> None:
        """Prepare the surfaces.

        Args:
            width: Width of the edges [mm].
            components: Surfaces with a soft edge, by component index.

        Raises:
            ValueError: If the edge is wider than a surface or an opening.
        """
        self.width = width
        self._geometries = {}
        for index, component in components.items():
            geometry = component.geometry
            sizes = [as_float(size) for size in _half_sizes(geometry)]
            if isinstance(geometry, AnnularPlaneGeometry):
                sizes = [sizes[0], (sizes[1] - sizes[0]) / 2.0]
            if min(sizes) < width / 2.0:
                raise ValueError(
                    f"edge_width={width} mm is too wide for surface "
                    f"{component.name!r}, which has a half size of {min(sizes):.4g} mm."
                )
            self._geometries[index] = (geometry, _widened(geometry, width / 2.0))
        self._draws: list[_EdgeDraw] = []

    @classmethod
    def from_ir(
        cls, ir: SceneIR, components: Sequence[BaseComponent]
    ) -> SoftEdges | None:
        """The soft edges that the scene's sampling policy asks for.

        Faces of a closed body keep hard edges: a ray that misses one of them
        near its rim meets the next one, so its edge does not end the body.

        Args:
            ir: The lowered scene.
            components: ``scene.surfaces``.

        Returns:
            The soft edges, or ``None`` if ``edge_width`` is 0.

        Raises:
            ValueError: If ``edge_width`` is negative.
        """
        width = float(ir.sampling.edge_width)
        if width == 0.0:
            return None
        if not width > 0.0:
            raise ValueError(f"edge_width must not be negative, got {width}.")
        closed = {i for volume in ir.volumes for i in volume.boundary_primitive_ids}
        return cls(
            width,
            {
                i: component
                for i, component in enumerate(components)
                if i not in closed and _half_sizes(component.geometry) is not None
            },
        )

    def __contains__(self, index: int) -> bool:
        """Whether a component has a soft edge."""
        return index in self._geometries

    def start_bounce(self) -> None:
        """Forget the draws of the last bounce."""
        self._draws.clear()

    def intersect(
        self,
        index: int,
        component: BaseComponent,
        rays: NSQRayBundle,
        transform: tuple[np.ndarray, np.ndarray],
        rng: NSQRng,
    ) -> tuple[Any, Any, Any, Any]:
        """Intersect the rays with a surface and draw at its edge.

        Args:
            index: Component index.
            component: The surface.
            rays: Current rays.
            transform: Its local-to-global ``(translation, rotation)``.
            rng: Keyed RNG.

        Returns:
            ``(t, normals, hit_mask, n_geom)``, as ``BaseComponent.intersect``.
        """
        geometry, wide = self._geometries[index]
        wide_component = copy.copy(component)
        wide_component.geometry = wide
        t, normals, hit, n_geom = wide_component._intersect_with_transform(
            rays, *transform
        )
        translation, rotation = (be.array(part) for part in transform)
        reach = be.where(hit, t, be.zeros_like(t))
        points = be.stack(
            [rays.x + reach * rays.L, rays.y + reach * rays.M, rays.z + reach * rays.N],
            axis=1,
        )
        local = (points - translation) @ rotation
        x = _inside_distance(geometry, local[:, 0], local[:, 1]) / self.width + 0.5

        hit_np = to_numpy(hit).astype(bool)
        x_np = to_numpy(x)
        in_edge = hit_np & (x_np > 0.0) & (x_np < 1.0)
        taken = hit_np & (x_np > 0.0)
        if in_edge.any():
            edge = be.array(in_edge)
            x = be.where(edge, x, be.ones_like(x) * 0.5)
            p = be.clip(
                be.sin(0.5 * be.pi * x) ** 2, _MIN_PROBABILITY, 1.0 - _MIN_PROBABILITY
            )
            u = rng.uniform(
                to_numpy(rays.ray_id),
                to_numpy(rays.bounce),
                EventSlot.EDGE,
                offset=index,
            )
            taken &= ~in_edge | (u < to_numpy(p))
            p_det = _detach(p)
            weight = be.where(be.array(taken), p / p_det, (1.0 - p) / (1.0 - p_det))
            self._draws.append(_EdgeDraw(index, to_numpy(t), in_edge, taken, weight))
        hit = be.array(taken)
        t = be.where(hit, t, be.ones_like(t) * be.inf)
        return t, normals, hit, n_geom

    def apply_weights(self, rays: NSQRayBundle, hits: BounceHits) -> None:
        """Give the rays the flux factors of the edges they met this bounce.

        A choice at a surface behind the ray's nearest hit had no effect.

        Args:
            rays: Current rays, changed in place.
            hits: Nearest hits of this bounce.
        """
        t_component = np.where(hits.comp_first, to_numpy(hits.t_min), np.inf)
        t_nearest = np.where(hits.det_first, to_numpy(hits.det_t_safe), t_component)
        for draw in self._draws:
            struck = draw.taken & hits.comp_first & (hits.comp_idx == draw.index)
            passed = ~draw.taken & (draw.t < t_nearest)
            met = be.array(draw.in_edge & (struck | passed))
            rays.flux = rays.flux * be.where(
                met, draw.weight, be.ones_like(draw.weight)
            )
