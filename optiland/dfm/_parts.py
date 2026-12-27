"""The physical parts of an optical system: pieces of glass and mirrors.

Optiland describes a system by its surfaces. This module groups them into parts
and finds how large each part has to be.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.coordinate_system import transform
from optiland.dfm._shape import Shape, sag
from optiland.iso10110.elements import is_air

if TYPE_CHECKING:
    from collections.abc import Mapping

    from optiland.dfm._rules import RuleSet
    from optiland.materials.base import BaseMaterial
    from optiland.optic import Optic
    from optiland.surfaces.standard_surface import Surface

_PUPIL_RINGS = 6
_SAG_RADII = 65
#: Largest decenter in mm and tilt in radians between faces that share an axis.
_COAXIAL = 1e-4


def number(value) -> float:
    """Return a scalar or an array of one element as a float."""
    return float(np.asarray(be.to_numpy(be.array(value))).ravel()[0])


@dataclass(frozen=True)
class Beam:
    """The rays that reach one surface.

    Attributes:
        radius: Distance of the outermost ray from the surface vertex, in mm.
        lost: Fraction of the traced rays that never got here.
        direction: +1 if the rays arrive travelling towards the surface's own
            +z, else -1.
    """

    radius: float
    lost: float
    direction: int


def trace_beams(optic: Optic) -> list[Beam]:
    """Trace all fields and wavelengths and measure the beam on each surface.

    Works on a copy, so the optic keeps its recorded rays.
    """
    optic = deepcopy(optic)
    surfaces = optic.surfaces.surfaces
    radius, arrived, total = np.zeros(len(surfaces)), np.zeros(len(surfaces)), 0
    # mean direction of the rays behind each surface
    behind = np.tile([0.0, 0.0, 1.0], (len(surfaces), 1))
    for hx, hy in optic.fields.get_field_coords():
        for wavelength in optic.wavelengths:
            rays = optic.trace(
                hx, hy, number(wavelength.value), _PUPIL_RINGS, "hexapolar"
            )
            total += be.size(rays.x)
            alive = True
            for k, surface in enumerate(surfaces[1:], start=1):
                r, power, direction = _hits(surface)
                # a ray that this surface blocks still has to be let in by the
                # part, so it is dropped only from the next surface on
                here = alive & np.isfinite(r)
                if here.any():
                    radius[k] = max(radius[k], r[here].max())
                    behind[k] = direction[:, here].mean(axis=1)
                arrived[k] += here.sum()
                alive = here & np.isfinite(power) & (power > 0)
    return [
        Beam(
            radius=float(radius[k]),
            lost=float(1 - arrived[k] / total),
            direction=1 if behind[max(k - 1, 0)] @ axis_of(surface) >= 0 else -1,
        )
        for k, surface in enumerate(surfaces)
    ]


def _hits(surface: Surface) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return radius, intensity and direction cosines of the recorded rays."""
    x, y, _ = transform(surface.x, surface.y, surface.z, surface, is_global=True)
    r = np.hypot(be.to_numpy(x), be.to_numpy(y))
    direction = np.stack([be.to_numpy(c) for c in (surface.L, surface.M, surface.N)])
    return r, np.asarray(be.to_numpy(surface.intensity)), direction


def _frame(surface: Surface) -> tuple[np.ndarray, np.ndarray]:
    """Return vertex and rotation matrix of a surface in global coordinates."""
    vertex, rotation = surface.geometry.cs.get_effective_transform()
    return np.asarray(be.to_numpy(vertex)).ravel(), np.asarray(be.to_numpy(rotation))


def axis_of(surface: Surface) -> np.ndarray:
    """Return the direction of the local z axis in global coordinates."""
    return _frame(surface)[1][:, 2]


def offset_between(first: Surface, second: Surface) -> tuple[float, bool]:
    """Return how far the second surface is behind the first.

    Returns:
        The distance of the vertices along the axis of the first surface,
        positive towards its +z, and whether both surfaces share that axis.
    """
    vertex, rotation = _frame(first)
    other, _ = _frame(second)
    x, y, z = rotation.T @ (other - vertex)
    tilt = np.linalg.norm(np.cross(rotation[:, 2], axis_of(second)))
    return float(z), bool(math.hypot(x, y) < _COAXIAL and tilt < _COAXIAL)


def aperture_radius(surface: Surface) -> float | None:
    """Return the outermost reach of a physical aperture, or None."""
    if surface.aperture is None:
        return None
    extent = [abs(number(value)) for value in surface.aperture.extent]
    return max(extent) if all(map(math.isfinite, extent)) else None


@dataclass
class Face:
    """One polished face of a part.

    Attributes:
        index: Surface number.
        surface: The surface.
        material_side: +1 if the material of the part is on the +z side.
        clear_diameter: Diameter of the beam on the face.
        diameter: Outside diameter of the part.
    """

    index: int
    surface: Surface
    material_side: int
    clear_diameter: float
    diameter: float

    @property
    def radius(self) -> float:
        """Radius of curvature at the vertex; infinite for a flat."""
        return number(getattr(self.surface.geometry, "radius", math.inf))

    @cached_property
    def clear_shape(self) -> Shape:
        """The face over its clear aperture."""
        return Shape(self.surface.geometry, self.clear_diameter / 2)

    @property
    def is_measurable(self) -> bool:
        """Whether there is a clear aperture with a shape in it."""
        return self.clear_diameter > 0 and self.clear_shape.is_defined

    @property
    def is_aspheric(self) -> bool:
        """Whether the face is not a sphere."""
        return self.is_measurable and self.clear_shape.is_aspheric

    @property
    def is_mirror(self) -> bool:
        """Whether the face reflects."""
        return self.surface.interaction_model.is_reflective


@dataclass
class Part:
    """One piece of glass with two faces, or a mirror with one.

    Attributes:
        label: Name for people.
        faces: Its faces.
        material: Its material; None for a mirror.
        thickness: Center thickness; None for a mirror.
        rules: The rule set to check it with.
        diameter_from: Where the outside diameter comes from.
        is_coaxial: Whether the two faces share an axis.
        bare: The same part cut down to its clear aperture, if the outside
            diameter is only an assumption.
    """

    label: str
    faces: list[Face]
    material: BaseMaterial | None
    thickness: float | None
    rules: RuleSet
    diameter_from: str = ""
    is_coaxial: bool = True
    bare: Part | None = field(default=None, repr=False)

    @property
    def surfaces(self) -> tuple[int, ...]:
        """Surface numbers of the faces."""
        return tuple(face.index for face in self.faces)

    @property
    def diameter(self) -> float:
        """Outside diameter."""
        return self.faces[0].diameter

    @property
    def is_lens(self) -> bool:
        """Whether this is a piece of glass with two coaxial faces."""
        return self.thickness is not None and self.is_coaxial

    @property
    def is_aspheric(self) -> bool:
        """Whether a face is not a sphere."""
        return any(face.is_aspheric for face in self.faces)

    def cut_down(self) -> Part:
        """Return the part with its clear aperture as outside diameter."""
        clear = max(face.clear_diameter for face in self.faces)
        return replace(
            self, faces=[replace(face, diameter=clear) for face in self.faces]
        )

    def thickness_profile(self, diameter: float) -> np.ndarray:
        """Return the thickness from the center (first) to the edge (last).

        At each radius it is the smallest one around the axis. A face that ends
        before the edge goes on flat, as a ground bevel would.
        """
        front, back = self.faces
        return self.thickness + front.material_side * gap_profile(
            front.surface, back.surface, diameter, front.material_side
        )


def gap_profile(
    first: Surface, second: Surface, diameter: float, side: int = 1
) -> np.ndarray:
    """Return how much the distance between two faces changes from the center.

    Args:
        first: The first face.
        second: The second face.
        diameter: Diameter to go out to.
        side: +1 if the second face is on the +z side of the first.

    Returns:
        The signed change in z, from center to edge. Of all directions around the
        axis, the one in which the faces come closest.
    """
    r = np.linspace(0.0, diameter / 2, _SAG_RADII)
    symmetric = first.geometry.is_symmetric and second.geometry.is_symmetric
    angles = np.pi / 2 + np.linspace(0, 2 * np.pi, 1 if symmetric else 25)
    x, y = np.outer(np.cos(angles), r), np.outer(np.sin(angles), r)
    change = _extended(sag(second.geometry, x, y)) - _extended(
        sag(first.geometry, x, y)
    )
    return side * (side * change).min(axis=0)


def _extended(z: np.ndarray) -> np.ndarray:
    """Continue each line of sags flat from where it ends."""
    ends = np.where(np.isfinite(z), np.arange(z.shape[1]), 0)
    return np.take_along_axis(z, np.maximum.accumulate(ends, axis=1), axis=1)


def is_solid(material: BaseMaterial | None) -> bool:
    """Whether a material is a solid part and not air."""
    return not is_air(material)


def _same_medium(surface: Surface, wavelengths: list[float]) -> bool:
    """Whether a surface is only a marker inside one piece of glass."""
    if surface.interaction_model.is_reflective:
        return False
    before, after = surface.material_pre, surface.material_post
    if before is after:
        return True
    files = [getattr(material, "filename", None) for material in (before, after)]
    if None not in files:
        return files[0] == files[1]
    return all(
        abs(number(before.n(w)) - number(after.n(w))) < 1e-9 for w in wavelengths
    )


def piece_spans(optic: Optic) -> list[tuple[int, int]]:
    """Return the first and last surface number of each piece of glass.

    Markers inside the glass are skipped, and the way back through a piece after
    a mirror at its rear is not a second piece.
    """
    surfaces = optic.surfaces.surfaces
    spans = []
    first = None
    wavelengths = [number(wavelength.value) for wavelength in optic.wavelengths]
    for k in range(1, len(surfaces) - 1):
        surface = surfaces[k]
        if first is not None and _same_medium(surface, wavelengths):
            continue
        if first is not None:
            spans.append((first, k))
            first = None
        after_mirror = surface.interaction_model.is_reflective
        if is_solid(surface.material_post) and not after_mirror:
            first = k
    return spans


def outside_diameter(
    faces: Mapping[int, tuple[Surface, float]],
    rules: RuleSet,
    given: float | None,
    apertures_are_edges: bool,
) -> tuple[float, str]:
    """Return the outside diameter of a part and where it comes from.

    Args:
        faces: Surface number to the surface and its clear diameter.
        rules: The rule set, for the margin outside the clear aperture.
        given: The diameter that the user gave, if any.
        apertures_are_edges: Whether a physical aperture is the edge of the
            part. Otherwise it is the clear aperture.
    """
    if given is not None:
        return float(given), "given"
    clear = max(diameter for _, diameter in faces.values())
    edges = [
        2 * radius
        for surface, _ in faces.values()
        # the aperture of a stop is a diaphragm, not the edge of the glass
        if not surface.is_stop and (radius := aperture_radius(surface)) is not None
    ]
    if edges and apertures_are_edges:
        return max([clear, *edges]), "physical aperture"
    if edges:
        return rules.with_margin(max(clear, *edges)), "physical aperture plus margin"
    return rules.with_margin(clear), "traced rays plus margin"
