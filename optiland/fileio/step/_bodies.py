"""Glass bodies of an optic: which surfaces bound them, where, and how wide."""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.fileio.step._chamfer import (
    Chamfer,
    default_chamfer_width,
    fit_chamfer,
    outline,
)
from optiland.fileio.step._profile import (
    Profile,
    build_profile,
    is_rotationally_symmetric,
    sag_at,
)
from optiland.iso10110._beam import beam_semi_diameters, surface_placement
from optiland.iso10110.elements import identify_elements
from optiland.materials import (
    AbbeMaterial,
    AbbeMaterialE,
    IdealMaterial,
    MaterialAtConditions,
    OffsetMaterial,
)
from optiland.physical_apertures import RadialAperture

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from optiland.iso10110.elements import LensElement
    from optiland.materials import BaseMaterial
    from optiland.optic import Optic
    from optiland.surfaces.standard_surface import Surface

# Tilts (rad) and offsets (mm) below these are rounding, also in float32.
_TILT = 1e-6
_OFFSET = 1e-5
# Names of everything that is not glass, which no lens may have.
REFERENCE_NAME = "reference_geometry"
STOP_NAME = "stop"
IMAGE_NAME = "image"
APERTURES_NAME = "clear_apertures"
_RESERVED_NAMES = (REFERENCE_NAME, STOP_NAME, IMAGE_NAME, APERTURES_NAME)


@dataclass(frozen=True)
class Face:
    """One optical face of a body.

    Attributes:
        profile: Shape of the optical surface.
        vertex: z of the surface vertex in the body frame.
        edge: Semi-diameter of the optical surface.
        rim: z where the optical surface ends, in the body frame.
        ring: Outer radius of the face. If it is more than *edge*, a flat ring
            fills the rest. If it is less than the semi-diameter of the body, a
            chamfer joins it to the cylinder.
        side: z where the cylinder starts, in the body frame.
        name: Name of the surface, such as ``surface_3``.
    """

    profile: Profile
    vertex: float
    edge: float
    rim: float
    ring: float
    side: float
    name: str


@dataclass(frozen=True)
class _SizedElement:
    """A lens element with its cut to size settled.

    Attributes:
        element: The lens element.
        index: Zero-based index of the element.
        vertices: Vertex of each surface along the axis of the first one.
        edges: Semi-diameter up to which each surface keeps its optical shape.
        rim: Mechanical semi-diameter.
        chamfers: Chamfer of each surface, or None where its edge stays sharp.
    """

    element: LensElement
    index: int
    vertices: list[float]
    edges: list[float]
    rim: float
    chamfers: list[Chamfer | None]


@dataclass(frozen=True)
class Body:
    """One piece of glass, described in the frame of its lower-z face.

    Attributes:
        name: Name by position, such as ``lens_1_0``.
        glass_name: Name the user gave to the piece, if any.
        material: Name of the glass.
        material_description: The glass with its maker and code where known, such as
            ``SCHOTT N-BK7, glass code 517642``.
        density: Density of the glass in g/cm³, or None if it is unknown.
        semi_diameter: Mechanical semi-diameter.
        front: Face at lower z in the body frame.
        rear: Face at higher z in the body frame.
        position: Origin of the body frame in the global frame.
        rotation: Rotation matrix from the body frame to the global frame.
    """

    name: str
    glass_name: str | None
    material: str
    material_description: str
    density: float | None
    semi_diameter: float
    front: Face
    rear: Face
    position: NDArray[np.floating]
    rotation: NDArray[np.floating]


@dataclass(frozen=True)
class Lens:
    """A lens element: one piece of glass, or several that are cemented together.

    Attributes:
        name: Name by position, such as ``lens_1``.
        pieces: The pieces of glass, in the order of the surfaces.
    """

    name: str
    pieces: list[Body]

    @property
    def base(self) -> Body:
        """The piece at the lowest z along the axis. Its frame is that of the lens."""
        axis = self.pieces[0].rotation[:, 2]
        return min(self.pieces, key=lambda piece: float(piece.position @ axis))


def _reject_mirror(element: LensElement) -> None:
    """Raise if light turns back inside the glass, as in a Mangin mirror."""
    for index, surface in zip(element.surface_indices, element.surfaces, strict=True):
        if surface.interaction_model.is_reflective:
            raise NotImplementedError(
                f"Surface {index} is a mirror on the glass between surfaces "
                f"{element.surface_indices[0]} and {element.surface_indices[-1]}. STEP "
                "export does not support mirrors yet. Use elements to leave it out."
            )


def _axial_positions(element: LensElement) -> list[float]:
    """Return the vertices of *element* along the axis of its first surface."""
    origin, rotation = surface_placement(element.surfaces[0])
    axis = rotation[:, 2]
    positions = []
    for index, surface in zip(element.surface_indices, element.surfaces, strict=True):
        position, other = surface_placement(surface)
        offset = position - origin
        tilted = np.linalg.norm(other[:, 2] - axis) > _TILT
        if tilted or np.linalg.norm(np.cross(axis, offset)) > _OFFSET:
            raise NotImplementedError(
                f"Surface {index} is tilted or decentered relative to surface "
                f"{element.surface_indices[0]} of the same lens. STEP export "
                "supports tilted and decentered lenses, but not wedged ones."
            )
        positions.append(float(offset @ axis))
    return positions


def _set_semi_diameter(surface: Surface) -> float | None:
    """Return the size the user gave to the surface, or None if there is none.

    It is the radius of the circle around the aperture. An aperture without an outer
    limit is no size, and neither is a semi-aperture from a paraxial update.
    """
    aperture = surface.aperture
    if aperture is not None:
        extent = [float(np.ravel(be.to_numpy(be.array(v)))[0]) for v in aperture.extent]
        if np.isfinite(extent).all():
            if type(aperture) is RadialAperture:
                return extent[1]
            x, y = np.meshgrid(
                np.linspace(*extent[:2], 257), np.linspace(*extent[2:], 257)
            )
            inside = be.to_numpy(aperture.contains(be.array(x), be.array(y)))
            return float(np.max(np.hypot(x, y)[inside], initial=0.0))
    if surface.semi_aperture is None or surface.semi_aperture_is_derived:
        return None
    return abs(float(np.ravel(be.to_numpy(be.array(surface.semi_aperture)))[0]))


def _clear_semi_diameters(
    element: LensElement, optic: Optic, fallback: float | None
) -> list[float]:
    """Return the semi-diameter of the used area of each surface.

    An aperture or semi-aperture set on the surface wins over the traced beam.
    *fallback* is used for a surface with neither, and None makes that an error.
    """
    beam = None
    sizes = []
    for index, surface in zip(element.surface_indices, element.surfaces, strict=True):
        size = _set_semi_diameter(surface)
        if size is None:
            beam = beam_semi_diameters(optic) if beam is None else beam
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


def _gaps(
    element: LensElement,
    vertices: Sequence[float],
    edges: Sequence[float],
    rim: float,
    chamfers: Sequence[Chamfer | None],
) -> NDArray[np.floating]:
    """Return the thickness of each piece over the semi-diameter, NaN if undefined."""
    r = np.linspace(0.0, rim, 257)
    starts = [chamfer.radius for chamfer in chamfers if chamfer]
    r = np.sort(np.concatenate([r, starts]))
    z = np.array(
        [
            vertex + outline(surface, edge, r, chamfer)
            for surface, vertex, edge, chamfer in zip(
                element.surfaces, vertices, edges, chamfers, strict=True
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
    sharp = [None] * len(own)
    for edges in ([rim] * len(own), own):
        gaps = _gaps(element, vertices, edges, rim, sharp)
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


def _chamfers(
    element: LensElement,
    vertices: Sequence[float],
    edges: Sequence[float],
    rim: float,
    widths: Mapping[int, float],
) -> list[Chamfer | None]:
    """Return the chamfer of each surface. Cement interfaces have none.

    Args:
        element: The lens element.
        vertices: Vertex of each surface along the axis.
        edges: Semi-diameter up to which each surface keeps its optical shape.
        rim: Mechanical semi-diameter.
        widths: Requested width in mm by surface index. The other outer surfaces
            get the default width, or stay sharp if there is no room for it.
    """
    default = default_chamfer_width(2.0 * rim)
    last = len(vertices) - 1
    inward = np.sign(vertices[-1] - vertices[0])

    def fit(use_default: bool) -> list[Chamfer | None] | None:
        chamfers: list[Chamfer | None] = [None] * len(vertices)
        for local, into in ((0, inward), (last, -inward)):
            index = element.surface_indices[local]
            width = widths.get(index, default if use_default else 0.0)
            if width == 0:
                continue
            surface = element.surfaces[local]
            chamfers[local] = fit_chamfer(surface, edges[local], rim, into, width)
            if chamfers[local] is None:
                return None
        gaps = _gaps(element, vertices, edges, rim, chamfers)
        return chamfers if np.all(gaps > 0) else None

    chamfers = fit(use_default=True)
    if chamfers is not None:
        return chamfers
    chamfers = fit(use_default=False)
    ends = f"surfaces {element.surface_indices[0]} and {element.surface_indices[-1]}"
    if chamfers is None:
        raise ValueError(
            f"The lens between {ends} has no room for the requested chamfers. Pass a "
            "smaller width, or 0 for a sharp edge."
        )
    warnings.warn(
        f"The lens between {ends} has no room for the default chamfer of "
        f"{default:g} mm, so its edges stay sharp in the STEP model.",
        stacklevel=5,
    )
    return chamfers


def _size_element(
    optic: Optic,
    element: LensElement,
    position: int,
    diameter: float | None,
    widths: Mapping[int, float],
) -> _SizedElement:
    """Settle the size of an element, by default the largest clear diameter."""
    _reject_mirror(element)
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
    chamfers = _chamfers(element, vertices, edges, rim, widths)
    return _SizedElement(element, position, vertices, edges, rim, chamfers)


def _without_repeats(sized: list[_SizedElement]) -> list[_SizedElement]:
    """Return the elements without those that light passes again, after a mirror."""
    kept: list[_SizedElement] = []
    ends: list[NDArray[np.floating]] = []
    for item in sized:
        own = np.array(
            [surface_placement(item.element.surfaces[k])[0] for k in (0, -1)]
        )
        for other, both in zip(kept, ends, strict=True):
            if min(np.max(np.abs(own - e)) for e in (both, both[::-1])) < _OFFSET:
                warnings.warn(
                    f"lens_{item.index} is at the place of lens_{other.index}, so it "
                    "is taken as a second pass through the same glass and left out.",
                    stacklevel=4,
                )
                break
        else:
            kept.append(item)
            ends.append(own)
    return kept


def _warn_about_collision(first: _SizedElement, second: _SizedElement) -> None:
    """Warn if two coaxial neighbours run into each other away from the axis."""
    rear, front = first.element.surfaces[-1], second.element.surfaces[0]
    rear_position, rear_rotation = surface_placement(rear)
    front_position, front_rotation = surface_placement(front)
    axis = rear_rotation[:, 2]
    offset = front_position - rear_position
    if (
        np.linalg.norm(front_rotation[:, 2] - axis) > _TILT
        or np.linalg.norm(np.cross(axis, offset)) > _OFFSET
    ):
        return
    r = np.linspace(0.0, min(first.rim, second.rim), 257)
    distance = float(offset @ axis)
    direction = distance or first.vertices[-1] - first.vertices[0]
    gap = (
        distance
        + outline(front, second.edges[0], r, second.chamfers[0])
        - outline(rear, first.edges[-1], r, first.chamfers[-1])
    )
    if np.min(gap * np.sign(direction)) < -_OFFSET:
        warnings.warn(
            f"lens_{first.index} and lens_{second.index} overlap near their edges in "
            "the STEP model. Set apertures or pass smaller diameters.",
            stacklevel=4,
        )


def _material_name(material: BaseMaterial) -> str:
    """Return the glass name. A glass known by its index only starts with "n="."""
    while isinstance(material, MaterialAtConditions | OffsetMaterial):
        material = material.material
    name = material.display_name
    by_index = isinstance(material, IdealMaterial | AbbeMaterial | AbbeMaterialE)
    return f"n={name}" if by_index else name


def _material_description(material: BaseMaterial) -> str:
    """Return the glass name with its maker and glass code, where they are known."""
    text = _material_name(material)
    if material.manufacturer:
        text = f"{material.manufacturer.upper()} {text}"
    if material.glass_code:
        text = f"{text}, glass code {material.glass_code}"
    return text


def _build_lens(sized: _SizedElement) -> Lens:
    """Return the solids of one element, with one piece per cemented component."""
    element, vertices = sized.element, sized.vertices
    rings = [c.radius if c else sized.rim for c in sized.chamfers]
    # A wide chamfer can take away the whole flat ring and some of the surface.
    edges = [min(pair) for pair in zip(sized.edges, rings, strict=True)]
    profiles = [
        build_profile(surface.geometry, edge)
        for surface, edge in zip(element.surfaces, edges, strict=True)
    ]

    def face(j: int, origin: float) -> Face:
        vertex, chamfer = vertices[j] - origin, sized.chamfers[j]
        sag = float(sag_at(element.surfaces[j].geometry, np.array([edges[j]]))[0])
        return Face(
            profile=profiles[j],
            vertex=vertex,
            edge=edges[j],
            rim=vertex + sag,
            ring=rings[j],
            side=vertex + (chamfer.side if chamfer else sag),
            name=f"surface_{element.surface_indices[j]}",
        )

    name = f"lens_{sized.index}"
    pieces = []
    for i in range(element.num_components):
        # After a mirror, light runs toward -z and the second surface is lower.
        low, high = sorted((i, i + 1), key=lambda j: vertices[j])
        position, rotation = surface_placement(element.surfaces[low])
        suffix = f"_{i}" if element.is_cemented else ""
        glass = element.glass_materials[i]
        pieces.append(
            Body(
                name=f"{name}{suffix}",
                glass_name=element.surfaces[i].glass_name,
                material=_material_name(glass),
                material_description=_material_description(glass),
                density=glass.density,
                semi_diameter=sized.rim,
                front=face(low, vertices[low]),
                rear=face(high, vertices[low]),
                position=position,
                rotation=rotation,
            )
        )
    return Lens(name, pieces)


def _with_part_names(lenses: list[Lens], system: str) -> list[Lens]:
    """Return *lenses* with the names from the user where there are any.

    CAD programs may merge parts of the same name, so a name that is already in
    use, also by the assembly *system*, gets the name by position as well.
    """
    taken: Counter[str | None] = Counter({system, *_RESERVED_NAMES})
    for lens in lenses:
        names = {lens.name, *(piece.name for piece in lens.pieces)}
        taken.update([*names, *(piece.glass_name for piece in lens.pieces)])

    def part_name(body: Body) -> str:
        if not body.glass_name or body.glass_name == body.name:
            return body.name
        if taken[body.glass_name] == 1:
            return body.glass_name
        return f"{body.glass_name} ({body.name})"

    return [
        replace(lens, pieces=[replace(p, name=part_name(p)) for p in lens.pieces])
        for lens in lenses
    ]


def _chamfer_widths(
    found: Sequence[LensElement], chamfers: Mapping[int, float] | float | None
) -> dict[int, float]:
    """Return the requested chamfer widths by surface index."""
    outer = {e.surface_indices[k] for e in found for k in (0, -1)}
    if chamfers is None:
        return {}
    widths = (
        dict(chamfers)
        if isinstance(chamfers, Mapping)
        else dict.fromkeys(outer, chamfers)
    )
    for index, width in widths.items():
        if index not in outer:
            raise ValueError(
                f"Surface {index} is not an outer surface of a lens, so it cannot "
                "have a chamfer."
            )
        if not 0 <= width < np.inf:
            raise ValueError("A chamfer width must be 0 or a positive number.")
    return widths


def optic_lenses(
    optic: Optic,
    elements: Sequence[int] | None,
    diameters: Mapping[int, float] | None,
    chamfers: Mapping[int, float] | float | None,
    system: str,
) -> list[Lens]:
    """Return the lenses of *optic* as solids.

    Args:
        optic: The optic.
        elements: Zero-based lens elements to include, or None for all.
        diameters: Mechanical diameter in mm by element index.
        chamfers: Chamfer width in mm by surface index, one width for all outer
            surfaces, or None for the default.
        system: Name of the assembly, which no part may have.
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
    widths = _chamfer_widths(found, chamfers)
    sized = [
        _size_element(optic, found[index], index, diameters.get(index), widths)
        for index in chosen
    ]
    sized = _without_repeats(sized)
    for first, second in zip(sized, sized[1:], strict=False):
        if second.index == first.index + 1:
            _warn_about_collision(first, second)
    return _with_part_names([_build_lens(item) for item in sized], system)
