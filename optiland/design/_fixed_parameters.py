"""Names of variables, and the parameters of a lens that are not variables.

A fixed parameter can be made a variable, to see what freeing it would give. The
glass of a surface counts as one: its index and Abbe number then shift freely in a
small range, around those of the real glass. The conic constant stands for any
asphericity of a surface: higher coefficients are not offered on their own.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.design._mtf import _array
from optiland.design._problem import _is_curved, _is_glass_gap
from optiland.geometries.standard import StandardGeometry
from optiland.materials.glass_table import GlassTable
from optiland.materials.gradient_material import GradientMaterial
from optiland.materials.offset import (
    WAVELENGTH_C,
    WAVELENGTH_D,
    WAVELENGTH_F,
    OffsetMaterial,
)
from optiland.optimization.scaling.linear import LinearScaler
from optiland.optimization.variable.base import VariableBehavior
from optiland.optimization.variable.variable import Variable

if TYPE_CHECKING:
    from optiland.optic import Optic
    from optiland.optimization import OptimizationProblem

# How far the glass trials go, in d-line index and Abbe number.
_INDEX_RANGE = 0.05
_ABBE_RANGE = 5.0
VARIABLE_WORDS = {
    "radius": "radius",
    "reciprocal_radius": "radius",
    "thickness": "thickness",
    "conic": "conic",
    "index": "index",
    "abbe": "Abbe number",
    "asphere_coeff": "asphere coefficient",
    "glass_nd": "glass",
    "glass_vd": "glass",
}


@dataclass(frozen=True)
class Parameter:
    """A parameter that is no variable. ``add`` makes it one."""

    name: str
    steps: tuple[float, ...]  # largest change that the linear model may use
    variables: tuple[tuple[str, dict[str, Any]], ...]


class _GlassVariable(VariableBehavior):
    """Shift of the d-line index or the Abbe number of the glass of a surface."""

    _moves_later_surfaces = False

    def __init__(self, optic: Optic, surface_number: int, of_index: bool) -> None:
        size = _INDEX_RANGE if of_index else _ABBE_RANGE
        super().__init__(optic, surface_number, scaler=LinearScaler(1 / size))
        self._of_index = of_index
        if not isinstance(self._material, OffsetMaterial):
            glass = OffsetMaterial(self._material)
            optic.updater.set_material(glass, surface_number)

    @property
    def _material(self) -> Any:
        return self.optic.surfaces[self.surface_number].material_post

    def get_value(self) -> float:
        glass = self._material
        return glass.delta_nd if self._of_index else glass.delta_vd

    def update_value(self, new_value: float) -> None:
        glass = self._material
        nd, vd = glass.delta_nd, glass.delta_vd
        shifts = (new_value, vd) if self._of_index else (nd, new_value)
        self.optic.updater.set_material(
            OffsetMaterial(glass.material, *shifts), self.surface_number
        )


class _GlassShift(Variable):
    """A :class:`_GlassVariable`, for the list of variables of a problem."""

    def _get_variable(self) -> VariableBehavior:
        return _GlassVariable(self.optic, self.surface_number, self.type == "glass_nd")


def number(value: Any) -> float:
    return float(_array(value).ravel()[0])


def _index_and_abbe(material: Any) -> tuple[float, float]:
    """The d-line index and the Abbe number, infinite without dispersion.

    ``AbbeMaterial.abbe`` is an array and not the method of the other materials.
    """
    d, f, c = (
        number(material.n(w)) for w in (WAVELENGTH_D, WAVELENGTH_F, WAVELENGTH_C)
    )
    return d, (d - 1) / (f - c) if abs(f - c) > 1e-12 else math.inf


def variable_name(variable: Variable) -> str:
    words = VARIABLE_WORDS.get(variable.type, variable.type.replace("_", " "))
    name = f"{words} {getattr(variable, 'surface_number', '')}".strip()
    extra = [
        str(variable.kwargs[key])
        for key in ("coeff_number", "coeff_index", "axis")
        if variable.kwargs.get(key) is not None
    ]
    return f"{name} ({', '.join(extra)})" if extra else name


def raw_value(variable: Variable) -> float:
    return number(variable.variable.get_value())


def free_parameter(
    optic: Optic, problem: OptimizationProblem, parameter: Parameter
) -> None:
    for kind, data in parameter.variables:
        if kind.startswith("glass_"):
            size = _INDEX_RANGE if kind == "glass_nd" else _ABBE_RANGE
            shift = _GlassShift(optic, kind, -size, size, **data)
            problem.variables.variables.append(shift)
        else:
            problem.add_variable(optic, kind, **data)


def describe_change(
    optic: Optic, variables: list[Variable], parameter: Parameter, start: list[float]
) -> str:
    """Where the optimizer took a freed parameter."""
    end = [raw_value(v) for v in variables]
    kind, data = parameter.variables[0]
    if kind.startswith("glass_"):
        return _glass_change(optic, data["surface_number"])
    if kind == "reciprocal_radius":
        old, new = ("flat" if c == 0 else f"{1 / c:.4g}" for c in (start[0], end[0]))
        return f"{old} to {new}"
    return f"{start[0]:.4g} to {end[0]:.4g}"


def _glass_change(optic: Optic, surface: int) -> str:
    glass = optic.surfaces[surface].material_post
    base = glass.material
    index, abbe = _index_and_abbe(base)
    new_index = index + number(glass.delta_nd)
    new_abbe = abbe + number(glass.delta_vd)
    text = f"nd {index:.4f} to {new_index:.4f}"
    if not math.isfinite(abbe):
        return text
    text += f", Vd {abbe:.1f} to {new_abbe:.1f}"
    table = GlassTable.load(include_user_catalogs=False).frame
    off = np.hypot(
        (table["nd"].to_numpy(float) - new_index) / 0.01,
        table["vd"].to_numpy(float) - new_abbe,
    )
    row = table.iloc[int(np.nanargmin(off))]
    return (
        f"{text}; closest glass {row['name']} ({row['catalog']}, "
        f"{row['nd']:.4f}, {row['vd']:.1f})"
    )


def fixed_parameters(optic: Optic, problem: OptimizationProblem) -> list[Parameter]:
    """What an optimizer could change on the lens but may not."""
    used = {
        (VARIABLE_WORDS.get(v.type), v.surface_number)
        for v in problem.variables
        if hasattr(v, "surface_number") and v.optic is optic
    }
    found = []
    for s in range(1, optic.surfaces.num_surfaces - 1):
        found += [
            p for word, p in _surface_parameters(optic, s) if (word, s) not in used
        ]
    return found


def _surface_parameters(optic: Optic, s: int) -> list[tuple[str, Parameter]]:
    surface = optic.surfaces[s]
    here = {"surface_number": s}
    size = abs(number(surface.semi_aperture or 1.0)) or 1.0
    refracts = getattr(surface.interaction_model, "interaction_type", "") != "thin_lens"
    glassy = _is_glass_gap(optic, s) or _is_glass_gap(optic, s - 1)
    works = refracts and (glassy or surface.interaction_model.is_reflective)
    found = []

    def offer(word: str, name: str, step: float, kind: str, **data: Any) -> None:
        parameter = Parameter(name, (step,), ((kind, here | data),))
        found.append((word, parameter))

    if works and _has_radius(surface.geometry):
        scaled = 10 * 0.1 / size  # the variable is 10 times the curvature
        offer("radius", f"radius {s}", scaled, "reciprocal_radius")
    thickness = number(surface.thickness)
    if thickness > 0:
        offer("thickness", f"thickness {s}", thickness / 100, "thickness")
    if works and _is_curved(optic, s) and _has_conic(surface.geometry):
        offer("conic", f"conic {s}", 1.0, "conic")
    if _is_glass_gap(optic, s) and _is_plain(surface.material_post):
        glass = _glass_parameter(optic, s)
        if glass is not None:
            found.append(("glass", glass))
    return found


def _has_radius(geometry: Any) -> bool:
    return isinstance(geometry, StandardGeometry) or not bool(
        be.isfinite(be.array(geometry.radius))
    )


def _has_conic(geometry: Any) -> bool:
    return isinstance(geometry, StandardGeometry) and hasattr(geometry, "k")


def _is_plain(material: Any) -> bool:
    return not isinstance(material, GradientMaterial | OffsetMaterial)


def _glass_parameter(optic: Optic, s: int) -> Parameter | None:
    """The glass of a surface, None if its data miss the d, F or C line."""
    here = {"surface_number": s}
    kinds = ["glass_nd"]
    try:
        abbe = _index_and_abbe(optic.surfaces[s].material_post)[1]
    except ValueError:
        return None
    if math.isfinite(abbe) and len(set(optic.wavelengths.get_wavelengths())) > 1:
        kinds.append("glass_vd")
    # The variables are scaled so that 1 is the end of their range.
    return Parameter(
        f"glass {s}", (1.0,) * len(kinds), tuple((kind, here) for kind in kinds)
    )
