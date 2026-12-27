"""Glass bodies of an optic: which surfaces bound them, where, and how wide."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.fileio.step._profile import (
    Profile,
    build_profile,
    is_rotationally_symmetric,
    sag_at,
)
from optiland.iso10110.elements import identify_elements
from optiland.physical_apertures import RadialAperture

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from optiland.iso10110.elements import LensElement
    from optiland.optic import Optic
    from optiland.surfaces.standard_surface import Surface

_ALIGNMENT = 1e-9


@dataclass(frozen=True)
class Face:
    """One optical face of a body.

    Attributes:
        profile: Shape of the optical surface.
        vertex: z of the surface vertex in the body frame.
        edge: Semi-diameter of the optical surface. If it is less than the
            semi-diameter of the body, a flat ring fills the rest.
        rim: z where the optical surface ends, in the body frame.
    """

    profile: Profile
    vertex: float
    edge: float
    rim: float


@dataclass(frozen=True)
class _SizedElement:
    """A lens element with its cut to size settled.

    Attributes:
        element: The lens element.
        number: One-based number of the element.
        vertices: Vertex of each surface along the axis of the first one.
        edges: Semi-diameter up to which each surface keeps its optical shape.
        rim: Mechanical semi-diameter.
    """

    element: LensElement
    number: int
    vertices: list[float]
    edges: list[float]
    rim: float


@dataclass(frozen=True)
class Body:
    """One piece of glass, described in the frame of its lower-z face.

    Attributes:
        name: Part name, such as ``L2a``.
        glass: Name of the glass.
        semi_diameter: Mechanical semi-diameter.
        front: Face at lower z in the body frame.
        rear: Face at higher z in the body frame.
        position: Origin of the body frame in the global frame.
        rotation: Rotation matrix from the body frame to the global frame.
    """

    name: str
    glass: str
    semi_diameter: float
    front: Face
    rear: Face
    position: NDArray[np.floating]
    rotation: NDArray[np.floating]


def _placement(surface: Surface) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    position, rotation = surface.geometry.cs.get_effective_transform()
    return (
        np.asarray(be.to_numpy(position), dtype=float).reshape(3),
        np.asarray(be.to_numpy(rotation), dtype=float).reshape(3, 3),
    )


def _axial_positions(element: LensElement) -> list[float]:
    """Return the vertices of *element* along the axis of its first surface."""
    origin, rotation = _placement(element.surfaces[0])
    axis = rotation[:, 2]
    positions = []
    for index, surface in zip(element.surface_indices, element.surfaces, strict=True):
        position, other = _placement(surface)
        offset = position - origin
        tilted = np.linalg.norm(other[:, 2] - axis) > _ALIGNMENT
        if tilted or np.linalg.norm(np.cross(axis, offset)) > _ALIGNMENT:
            raise NotImplementedError(
                f"Surface {index} is tilted or decentered relative to surface "
                f"{element.surface_indices[0]} of the same lens. STEP export "
                "supports tilted and decentered lenses, but not wedged ones."
            )
        positions.append(float(offset @ axis))
    return positions


def _beam_semi_diameters(optic: Optic) -> NDArray[np.floating]:
    """Return the height of the outermost ray on each surface over all fields.

    Real rays are traced because paraxial heights are far off in wide-angle lenses.
    """
    placements = [_placement(surface) for surface in optic.surfaces]
    size = np.zeros(len(placements))
    for field in optic.fields.get_field_coords():
        for wavelength in optic.wavelengths.get_wavelengths():
            optic.trace(*field, wavelength, num_rays=6, distribution="hexapolar")
            recorded = (optic.surfaces.x, optic.surfaces.y, optic.surfaces.z)
            points = np.stack([be.to_numpy(v) for v in recorded], axis=-1)
            reached = be.to_numpy(optic.surfaces.intensity) > 0
            for i, (position, rotation) in enumerate(placements):
                if not np.isfinite(position).all():
                    continue  # an object at infinity
                hits = points[i][reached[i]]
                local = (hits[np.isfinite(hits).all(axis=1)] - position) @ rotation
                if len(local):
                    size[i] = max(size[i], np.max(np.hypot(local[:, 0], local[:, 1])))
    return size


def _is_sized(surface: Surface) -> bool:
    """Whether the user gave the surface a size, rather than a paraxial update."""
    explicit = (
        surface.semi_aperture is not None and not surface.semi_aperture_is_derived
    )
    return surface.aperture is not None or explicit


def _clear_semi_diameters(
    element: LensElement, optic: Optic, fallback: float | None
) -> list[float]:
    """Return the semi-diameter of the used area of each surface.

    An aperture or semi-aperture set on the surface wins over the traced beam.
    *fallback* is used for a surface with neither, and None makes that an error.
    """
    beam = None
    sizes = []
    for local, index in enumerate(element.surface_indices):
        if _is_sized(element.surfaces[local]):
            size = element.semi_aperture(local, optic)
        else:
            beam = _beam_semi_diameters(optic) if beam is None else beam
            size = float(beam[index])
        if fallback is not None and not size > 0:
            size = fallback
        if not np.isfinite(size) or size <= 0:
            raise ValueError(
                f"No rays reach surface {index}, so its diameter is unknown. Set an "
                "aperture on it or pass a diameter for its lens."
            )
        sizes.append(size)
    return sizes


def _warn_about_outline(element: LensElement) -> None:
    for index, surface in zip(element.surface_indices, element.surfaces, strict=True):
        aperture = surface.aperture
        if aperture is None:
            continue
        if type(aperture) is not RadialAperture or aperture.r_min > 0:
            warnings.warn(
                f"The aperture of surface {index} is not a plain circle. The STEP "
                "model uses a round lens that covers its largest extent.",
                stacklevel=4,
            )


def _outline(
    surface: Surface, edge: float, r: NDArray[np.floating]
) -> NDArray[np.floating]:
    """Return the sag of a face that turns into a flat ring beyond *edge*."""
    return sag_at(surface.geometry, np.minimum(r, edge))


def _gaps(
    element: LensElement, vertices: Sequence[float], edges: Sequence[float], rim: float
) -> NDArray[np.floating]:
    """Return the thickness of each piece over the semi-diameter, NaN if undefined."""
    r = np.linspace(0.0, rim, 257)
    z = np.array(
        [
            vertex + _outline(surface, edge, r)
            for surface, vertex, edge in zip(
                element.surfaces, vertices, edges, strict=True
            )
        ]
    )
    return np.diff(z, axis=0) * np.sign(vertices[-1] - vertices[0])


def _optical_edges(
    element: LensElement, vertices: Sequence[float], clear: Sequence[float], rim: float
) -> list[float]:
    """Return how far out each surface keeps its optical shape.

    Surfaces run out to the rim if the pieces stay solid. If not, a surface ends
    at its own clear aperture, and a flat ring joins it to the rim.
    """
    own = [min(size, rim) for size in clear]
    for edges in ([rim] * len(own), own):
        gaps = _gaps(element, vertices, edges, rim)
        if np.all(gaps > 0):  # False for NaN too
            return edges
    solid = np.all(gaps > 0, axis=0)
    limit = np.linspace(0.0, rim, solid.size)[np.argmin(solid)]
    raise ValueError(
        f"The lens between surfaces {element.surface_indices[0]} and "
        f"{element.surface_indices[-1]} has no edge thickness at a diameter of "
        f"{2 * rim:.4g} mm: its surfaces meet at a diameter of about "
        f"{2 * limit:.4g} mm. Set a smaller aperture or pass a smaller diameter."
    )


def _glass_name(surface: Surface) -> str:
    material = surface.material_post
    name = getattr(material, "name", None)
    if name:
        return str(name)
    index = float(np.ravel(be.to_numpy(be.array(material.n(0.5876))))[0])
    return f"n={index:.5g}"


def _size_element(
    optic: Optic, element: LensElement, number: int, diameter: float | None
) -> _SizedElement:
    """Settle the size of an element, by default the largest clear diameter."""
    vertices = _axial_positions(element)
    _warn_about_outline(element)
    requested = None if diameter is None else diameter / 2.0
    clear = _clear_semi_diameters(element, optic, requested)
    rim = max(clear) if requested is None else requested
    edges = _optical_edges(element, vertices, clear, rim)
    for index, surface, edge in zip(
        element.surface_indices, element.surfaces, edges, strict=True
    ):
        if not is_rotationally_symmetric(surface.geometry, edge):
            raise NotImplementedError(
                f"Surface {index} ({surface.geometry}) is not rotationally "
                "symmetric. STEP export does not support freeform surfaces yet."
            )
    return _SizedElement(element, number, vertices, edges, rim)


def _warn_about_collision(first: _SizedElement, second: _SizedElement) -> None:
    """Warn if two coaxial neighbours run into each other away from the axis."""
    rear, front = first.element.surfaces[-1], second.element.surfaces[0]
    rear_position, rear_rotation = _placement(rear)
    front_position, front_rotation = _placement(front)
    axis = rear_rotation[:, 2]
    offset = front_position - rear_position
    if (
        np.linalg.norm(front_rotation[:, 2] - axis) > _ALIGNMENT
        or np.linalg.norm(np.cross(axis, offset)) > _ALIGNMENT
    ):
        return
    r = np.linspace(0.0, min(first.rim, second.rim), 257)
    distance = float(offset @ axis)
    gap = (
        distance
        + _outline(front, second.edges[0], r)
        - _outline(rear, first.edges[-1], r)
    )
    if np.min(gap * np.sign(distance)) < -_ALIGNMENT:
        warnings.warn(
            f"Lenses L{first.number} and L{second.number} overlap near their edges "
            "in the STEP model. Set apertures or pass smaller diameters.",
            stacklevel=4,
        )


def _build_bodies(sized: _SizedElement, tolerance: float) -> list[Body]:
    """Return the glass pieces of one element, one per cemented component."""
    element, vertices, edges = sized.element, sized.vertices, sized.edges
    profiles = [
        build_profile(surface.geometry, edge, tolerance)
        for surface, edge in zip(element.surfaces, edges, strict=True)
    ]
    bodies = []
    for i in range(element.num_components):
        # After a mirror, light runs toward -z and the second surface is lower.
        low, high = sorted((i, i + 1), key=lambda j: vertices[j])
        front, rear = (
            Face(
                profile=profiles[j],
                vertex=vertices[j] - vertices[low],
                edge=edges[j],
                rim=vertices[j]
                - vertices[low]
                + float(sag_at(element.surfaces[j].geometry, np.array([edges[j]]))[0]),
            )
            for j in (low, high)
        )
        position, rotation = _placement(element.surfaces[low])
        suffix = chr(ord("a") + i) if element.is_cemented else ""
        bodies.append(
            Body(
                name=f"L{sized.number}{suffix}",
                glass=_glass_name(element.surfaces[i]),
                semi_diameter=sized.rim,
                front=front,
                rear=rear,
                position=position,
                rotation=rotation,
            )
        )
    return bodies


def optic_bodies(
    optic: Optic,
    elements: Sequence[int] | None,
    diameters: Mapping[int, float] | None,
    tolerance: float,
) -> list[Body]:
    """Return the glass bodies of *optic*.

    Args:
        optic: The optic.
        elements: Zero-based lens elements to include, or None for all.
        diameters: Mechanical diameter in mm by element index.
        tolerance: Largest deviation of fitted surfaces, in mm.
    """
    found = identify_elements(optic)
    if not found:
        raise ValueError("The optic has no lens elements to export.")
    chosen = range(len(found)) if elements is None else elements
    diameters = dict(diameters or {})
    for index in (*chosen, *diameters):
        if not 0 <= index < len(found):
            raise ValueError(
                f"There is no lens element {index}. The optic has {len(found)}, "
                "numbered from 0."
            )
    for index, diameter in diameters.items():
        if not diameter > 0:
            raise ValueError(f"The diameter of element {index} must be positive.")
    sized = [
        _size_element(optic, found[index], index + 1, diameters.get(index))
        for index in chosen
    ]
    for first, second in zip(sized, sized[1:], strict=False):
        if second.number == first.number + 1:
            _warn_about_collision(first, second)
    return [body for item in sized for body in _build_bodies(item, tolerance)]
