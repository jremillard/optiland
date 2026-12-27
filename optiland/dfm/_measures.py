"""What each manufacturing rule measures.

A measure turns a part, a face, a cemented joint, a tolerance or the whole
system into one value. The bounds of a rule set are then compared with it. To
add a rule, write a function here with the ``@measure`` decorator; its name is
the name of the rule in the rule files.

A measure returns a :class:`Measurement`, ``None`` if the rule does not apply to
that part, or a :class:`Skip` if it applies but cannot be decided.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.dfm._glass import catalog_value, material_class
from optiland.dfm._parts import number

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.dfm._checker import Gap, Joint, PartTolerance
    from optiland.dfm._parts import Face, Part

#: Index ranges for which broadband coatings differ (Optimax, chapter 17).
_COATING_INDEX_LIMITS = (1.60, 1.70)
_D_LINE_UM = 0.5875618


@dataclass(frozen=True)
class Measurement:
    """A measured value.

    Attributes:
        value: The value.
        text: The value in words, without its unit.
        reference: What a bound given as a fraction refers to.
    """

    value: float | str
    text: str = ""
    reference: float = 0.0


@dataclass(frozen=True)
class Skip:
    """A rule that applies but cannot be decided."""

    reason: str


@dataclass(frozen=True)
class Measure:
    """A registered measure.

    Attributes:
        name: Name of the rule.
        scope: What it is applied to: ``"part"``, ``"face"``, ``"joint"``,
            ``"gap"``, ``"tolerance"`` or ``"system"``.
        label: The quantity in words.
        unit: Unit of the value.
        function: Turns the subject into a value.
    """

    name: str
    scope: str
    label: str
    unit: str
    function: Callable[[Any], Measurement | Skip | float | str | None]

    def __call__(self, subject: Any) -> Measurement | Skip | None:
        """Measure a subject."""
        value = self.function(subject)
        if value is None or isinstance(value, Measurement | Skip):
            return value
        return Measurement(value)


#: Every rule that a rule file can use, by name.
MEASURES: dict[str, Measure] = {}


def measure(scope: str, label: str, unit: str = "", name: str = "") -> Callable:
    """Register a function as a measure. The rule has its name, or ``name``."""

    def register(function: Callable) -> Callable:
        rule = name or function.__name__
        MEASURES[rule] = Measure(rule, scope, label, unit, function)
        return function

    return register


# --- Size and thickness of a part -------------------------------------------


@measure("part", "diameter", "mm")
def diameter(part: Part) -> float:
    """Outside diameter."""
    return part.diameter


@measure("part", "center thickness", "mm")
def center_thickness(part: Part) -> float | None:
    """Thickness on the axis."""
    return part.thickness if part.is_lens else None


@measure("part", "edge thickness", "mm")
def edge_thickness(part: Part) -> float | None:
    """Thickness at the outside diameter."""
    return _edge(part, part.diameter)


@measure("part", "edge thickness of the blank, 1 mm larger", "mm")
def edge_thickness_oversized(part: Part) -> float | None:
    """Thickness at a diameter 1 mm larger, where the blank is polished."""
    return _edge(part, part.diameter + 1.0)


def _edge(part: Part, at_diameter: float) -> float | None:
    if not part.is_lens:
        return None
    return float(part.thickness_profile(at_diameter)[-1])


@measure("part", "diameter to center thickness ratio")
def aspect_ratio(part: Part) -> float | None:
    """Diameter over center thickness."""
    if not part.is_lens or part.thickness <= 0:
        return None
    return part.diameter / part.thickness


@measure("part", "ratio of the thickest to the thinnest point")
def thickness_ratio(part: Part) -> float | None:
    """Largest over smallest thickness."""
    if not part.is_lens:
        return None
    profile = part.thickness_profile(part.diameter)
    # a part that cannot exist is reported by the geometry rules
    return float(profile.max() / profile.min()) if profile.min() > 0 else None


# --- Centering ---------------------------------------------------------------


def _is_spherical_lens(part: Part) -> bool:
    return part.is_lens and all(
        f.is_measurable and not f.is_aspheric for f in part.faces
    )


@measure("part", "centering (Karow) factor")
def centering_factor(part: Part) -> float | None:
    """How well two bell chucks center a lens: ``|D1 / R1 - D2 / R2|``.

    D is the clear aperture and R the signed radius of each face. The published
    form counts convex faces as positive, which is the same number.
    """
    if not _is_spherical_lens(part):
        return None
    if all(math.isinf(f.radius) for f in part.faces):
        return None  # a window has no axis to center
    front, back = part.faces
    return abs(front.clear_diameter / front.radius - back.clear_diameter / back.radius)


@measure("part", "distance between the centers of curvature", "mm")
def concentricity(part: Part) -> float | None:
    """Distance between the two centers of curvature of a meniscus."""
    if not _is_spherical_lens(part):
        return None
    front, back = part.faces
    if not front.radius * back.radius > 0 or math.isinf(front.radius + back.radius):
        return None
    return abs(front.radius - back.radius - front.material_side * part.thickness)


# --- Faces --------------------------------------------------------------------


@measure("face", "share of the diameter that the face covers")
def surface_reach(face: Face) -> float | None:
    """1 if the face exists out to its clear aperture, less if it ends before."""
    if face.clear_diameter <= 0 or face.clear_shape.is_defined:
        return None
    ends = np.isfinite(face.clear_shape.z).all(axis=0)
    return float(face.clear_shape.r[ends].max() / face.clear_shape.semi_diameter)


@measure("face", "radius of curvature", "mm")
def radius(face: Face) -> float | None:
    """Absolute vertex radius of a face that is not flat."""
    return None if math.isinf(face.radius) else abs(face.radius)


@measure("face", "radius of curvature", "mm")
def weakest_radius(face: Face) -> float:
    """Absolute vertex radius, infinite for a flat."""
    return abs(face.radius)


@measure("face", "radius to diameter ratio")
def radius_to_diameter(face: Face) -> float | None:
    """Radius over outside diameter; 0.5 is a hemisphere."""
    return None if math.isinf(face.radius) else abs(face.radius) / face.diameter


@measure("face", "sag", "mm")
def shallow_sag(face: Face) -> float | None:
    """Sag over the clear aperture of a face that is not flat."""
    if math.isinf(face.radius) or not face.is_measurable:
        return None
    return float(np.ptp(face.clear_shape.z))


@measure("face", "steepest slope", "°")
def slope(face: Face) -> float | None:
    """Steepest slope over the clear aperture."""
    return face.clear_shape.max_slope if face.is_measurable else None


@measure("face", "smallest concave radius", "mm")
def concave_radius(face: Face) -> float | None:
    """Smallest local radius where the face is hollow."""
    if not face.is_measurable:
        return None
    # glass on the +z side is hollow where the face curves towards -z
    return face.clear_shape.smallest_radius(-face.material_side)


@measure("part", "diameter outside the clear aperture", "mm")
def clear_aperture_margin(part: Part) -> Measurement | None:
    """Outside diameter minus clear aperture, if the diameter is known."""
    if part.diameter_from not in ("given", "physical aperture"):
        return None
    clear = max(face.clear_diameter for face in part.faces)
    return Measurement(part.diameter - clear, reference=clear)


# --- Aspheres and freeforms ---------------------------------------------------


@measure("part", "diameter of a part with an asphere", "mm")
def asphere_diameter(part: Part) -> float | None:
    """Outside diameter of a part with an aspheric face."""
    return part.diameter if part.is_aspheric else None


@measure("part", "center thickness of a part with an asphere", "mm")
def asphere_center_thickness(part: Part) -> float | None:
    """Center thickness of a part with an aspheric face."""
    return part.thickness if part.is_lens and part.is_aspheric else None


@measure("part", "diameter to largest thickness ratio of a part with an asphere")
def asphere_spring_factor(part: Part) -> float | None:
    """Diameter over the largest thickness of a part with an aspheric face."""
    if not part.is_lens or not part.is_aspheric:
        return None
    return float(part.diameter / part.thickness_profile(part.diameter).max())


@measure("face", "smallest concave radius of an asphere", "mm")
def asphere_concave_radius(face: Face) -> float | None:
    """Smallest local radius where an aspheric face is hollow."""
    return concave_radius(face) if face.is_aspheric else None


@measure("face", "departure from the best-fit sphere", "µm")
def asphere_departure(face: Face) -> float | None:
    """Peak-to-valley departure from the best-fit sphere."""
    return face.clear_shape.departure if face.is_aspheric else None


@measure("face", "slope of the departure from the best-fit sphere", "µm/mm")
def asphere_departure_slope(face: Face) -> float | None:
    """Steepest slope of the departure from the best-fit sphere."""
    return face.clear_shape.departure_slope if face.is_aspheric else None


@measure("face", "changes between convex and concave")
def asphere_inflections(face: Face) -> float | None:
    """Number of inflections along one radius."""
    return float(face.clear_shape.inflections) if face.is_aspheric else None


@measure("face", "r² coefficient of an asphere", "1/mm")
def asphere_r2_term(face: Face) -> float | None:
    """Size of the r² coefficient of an even asphere."""
    geometry = face.surface.geometry
    if type(geometry).__name__ != "EvenAsphere" or not len(geometry.coefficients):
        return None
    return abs(number(geometry.coefficients[0]))


# --- Gratings and diffractive faces --------------------------------------------


@measure("face", "narrowest diffractive zone or grating period", "µm")
def zone_width(face: Face) -> float | None:
    """Narrowest zone of a phase profile, or the period of a grating."""
    period = getattr(face.surface.geometry, "grating_period", None)
    if period is not None:
        return abs(number(period))
    profile = getattr(face.surface.interaction_model, "phase_profile", None)
    if profile is None or face.clear_diameter <= 0:
        return None
    line = np.linspace(-0.5, 0.5, 201) * face.clear_diameter
    x, y = (axis.ravel() for axis in np.meshgrid(line, line))
    inside = np.hypot(x, y) <= face.clear_diameter / 2
    x, y = be.array(x[inside]), be.array(y[inside])
    dx, dy, _ = profile.get_gradient(x, y, be.ones_like(x) * _D_LINE_UM)
    steepest = np.hypot(be.to_numpy(dx), be.to_numpy(dy)).max()
    return float(1000 * 2 * math.pi / steepest) if steepest > 0 else None


# --- Material -----------------------------------------------------------------


@measure("part", "kind of material", name="material_class")
def kind_of_material(part: Part) -> str | None:
    """Glass, crystal, chalcogenide, plastic, metal or unknown."""
    return None if part.material is None else material_class(part.material)


def _from_catalog(part: Part, key: str, what: str) -> float | str | Skip | None:
    if part.material is None:
        return None
    value = catalog_value(part.material, key)
    return (
        Skip(f"the material has no {what} in the catalog") if value is None else value
    )


@measure("part", "availability of the glass")
def glass_status(part: Part) -> float | str | Skip | None:
    """Status in the glass maker's catalog."""
    return _from_catalog(part, "glass_status", "availability")


@measure("part", "stain class of the glass")
def stain_class(part: Part) -> float | str | Skip | None:
    """Stain resistance class (FR), on the glass maker's own scale."""
    return _from_catalog(part, "stain_resistance", "stain class")


@measure("part", "stain class of a glass with an asphere")
def asphere_stain_class(part: Part) -> float | str | Skip | None:
    """Stain resistance class of a part with an aspheric face."""
    return stain_class(part) if part.is_aspheric else None


@measure("part", "acid resistance class of the glass")
def acid_class(part: Part) -> float | str | Skip | None:
    """Acid resistance class (SR), on the glass maker's own scale."""
    return _from_catalog(part, "acid_resistance", "acid resistance class")


@measure("part", "climatic resistance class of the glass")
def climate_class(part: Part) -> float | str | Skip | None:
    """Climatic resistance class (CR), on the glass maker's own scale."""
    return _from_catalog(part, "climatic_resistance", "climatic resistance class")


@measure("part", "alkali resistance class of the glass")
def alkali_class(part: Part) -> float | str | Skip | None:
    """Alkali resistance class (AR), on the glass maker's own scale."""
    return _from_catalog(part, "alkali_resistance", "alkali resistance class")


@measure("part", "glass transition temperature", "°C")
def glass_transition(part: Part) -> float | str | Skip | None:
    """Transition temperature."""
    return _from_catalog(part, "transition_temperature", "transition temperature")


@measure("part", "thermal expansion", "ppm/K")
def thermal_expansion(part: Part) -> float | Skip | None:
    """Coefficient of thermal expansion."""
    if part.material is None:
        return None
    value = part.material.thermal_expansion
    if value is None:
        return Skip("the material has no thermal expansion in the catalog")
    return 1e6 * value


@measure("joint", "thermal strain between the cemented parts", "ppm")
def cement_thermal_strain(joint: Joint) -> Measurement | Skip:
    """Difference in expansion times the temperature excursion."""
    values = [thermal_expansion(part) for part in (joint.first, joint.second)]
    skipped = next((value for value in values if isinstance(value, Skip)), None)
    if skipped is not None:
        return skipped
    excursion = joint.first.rules.temperature_excursion
    if excursion is None:
        return Skip("the rule set has no temperature_excursion")
    strain = abs(values[0] - values[1]) * excursion
    return Measurement(strain, f"{strain:.4g} over {excursion:g} K")


# --- Between parts and over the system ------------------------------------------


@measure("gap", "smallest air gap", "mm")
def air_gap(gap: Gap) -> float:
    """Smallest distance between two parts, where both faces are used."""
    return gap.smallest


@measure("system", "index ranges that need their own coating")
def coating_index_groups(parts: list[Part]) -> Measurement | Skip | None:
    """How many of the ranges below 1.60, 1.60 to 1.70 and above are used."""
    lenses = [part for part in parts if part.is_lens]
    try:
        indices = [number(part.material.n(_D_LINE_UM)) for part in lenses]
    except ValueError:
        return Skip("a material has no index at 0.5876 µm")
    groups = {sum(n > limit for limit in _COATING_INDEX_LIMITS) for n in indices}
    return Measurement(float(len(groups))) if groups else None


# --- Tolerances -----------------------------------------------------------------


@measure("tolerance", "radius tolerance", "% of the radius")
def tolerance_radius(tolerance: PartTolerance) -> float | None:
    """Half width of a radius tolerance over the radius."""
    if tolerance.kind != "radius":
        return None
    return 100 * tolerance.half_width / abs(tolerance.face.radius)


@measure("tolerance", "center thickness tolerance", "mm")
def tolerance_thickness(tolerance: PartTolerance) -> float | None:
    """Half width of a center thickness tolerance."""
    return tolerance.half_width if tolerance.kind == "thickness" else None


@measure("tolerance", "power tolerance", "fringes")
def tolerance_power(tolerance: PartTolerance) -> float | None:
    """Half width of a power tolerance."""
    return tolerance.half_width if tolerance.kind == "fringes" else None


@measure("tolerance", "irregularity tolerance", "fringes")
def tolerance_irregularity(tolerance: PartTolerance) -> float | None:
    """Half width of an irregularity tolerance."""
    return tolerance.half_width if tolerance.kind == "irregularity" else None


@measure("tolerance", "wedge that the tilt tolerance allows, at the edge", "mm")
def tolerance_wedge(tolerance: PartTolerance) -> float | None:
    """Edge runout of a face tilted by the half width of its tolerance."""
    if tolerance.kind != "surface_tilt":
        return None
    return tolerance.face.diameter * math.tan(math.radians(tolerance.half_width))


@measure("tolerance", "index tolerance")
def tolerance_index(tolerance: PartTolerance) -> float | None:
    """Half width of a refractive index tolerance."""
    return tolerance.half_width if tolerance.kind == "index" else None


@measure("tolerance", "Abbe number tolerance", "%")
def tolerance_abbe(tolerance: PartTolerance) -> float | None:
    """Half width of an Abbe number tolerance over the Abbe number."""
    if tolerance.kind != "abbe":
        return None
    return 100 * tolerance.half_width / abs(number(tolerance.part.material.abbe()))
