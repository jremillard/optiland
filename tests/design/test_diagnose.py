"""Tests for ``diagnose``: a lens is damaged in a known way, and it must tell."""

from __future__ import annotations

import json
import re

import pytest

import optiland.backend as be
from optiland.design import LensSpec, diagnose
from optiland.design._fixed_parameters import fixed_parameters
from optiland.materials import AbbeMaterial, IdealMaterial
from optiland.materials.data import DataMaterial
from optiland.materials.offset import OffsetMaterial
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem
from optiland.samples.objectives import CookeTriplet

pytestmark = [
    pytest.mark.filterwarnings("ignore:Gradient tracking"),
    pytest.mark.filterwarnings("ignore:Material"),
]

LAST_GAP = 6


def _spec(limit=17.0, metric="rms_spot_um", **options):
    return LensSpec(efl=50, fno=5, hfov=20).require(metric, max=limit, **options)


def _problem(lens, *gaps, wavelengths=(0.55,), **limits):
    """Spot sizes over the field, with thicknesses as variables."""
    problem = OptimizationProblem()
    for gap in gaps:
        problem.add_variable(lens, "thickness", surface_number=gap, **limits)
    for hx, hy in lens.fields.get_field_coords():
        for wavelength in wavelengths:
            data = {"optic": lens, "surface_number": -1, "Hx": hx, "Hy": hy}
            data |= {"num_rays": 4, "wavelength": wavelength}
            data |= {"distribution": "hexapolar"}
            problem.add_operand(
                "rms_spot_size", target=0, weight=10, input_data=data
            )
    return problem


def _refocus(lens, by):
    gap = float(be.to_numpy(lens.surfaces[LAST_GAP].thickness).ravel()[0])
    lens.updater.set_thickness(gap + by, LAST_GAP)
    return lens


def _sections(text):
    return [line[:10].strip() for line in text.splitlines() if line[0] != " "]


# -- the lens as it is ---------------------------------------------------------


def test_a_defocused_lens_is_explained_and_refocused(set_test_backend):
    lens = _refocus(CookeTriplet(), 0.5)
    before = json.dumps(lens.to_dict(), default=str)
    found = diagnose(lens, _spec(), _problem(lens, LAST_GAP))

    assert not found.report.passed
    cause = found.errors[0].parts[0]
    assert cause.name == "defocus and field curvature"
    assert cause.share > 0.8
    # The image plane is what is off, and surface 7 is the image.
    assert cause.surfaces[7] == pytest.approx(cause.size, rel=0.5)
    assert found.run.leaders == ("thickness 6",)
    assert found.run.leader_share == pytest.approx(1.0, abs=0.02)
    assert found.optimized.passed
    assert found.run.drift is None  # no trials for a lens that meets the spec
    assert json.dumps(lens.to_dict(), default=str) == before

    text = str(found)
    assert _sections(text) == [
        "VERDICT", "CAUSE", "WHERE", "STRAIN", "OPTIMIZER", "LEVERS"
    ]  # fmt: skip
    assert "and the lens then meets the spec" in text


@pytest.mark.parametrize("wavelength", ["primary", "all"])
def test_the_blur_agrees_with_the_verdict(wavelength):
    lens = CookeTriplet()
    spec = _spec(10.0, wavelength=wavelength)
    found = diagnose(lens, spec, optimize=False)
    # Both trace a hexapolar pupil, with 6 and with 8 rings.
    assert found.errors[0].size == pytest.approx(found.report.worst.value, rel=0.05)
    for error in found.errors:
        assert sum(p.share for p in error.parts) == pytest.approx(1.0)
        for part in error.parts:
            assert sum(part.surfaces.values()) == pytest.approx(part.size, rel=1e-5)
    assert len(found.errors[0].wavelengths) == 1
    assert len(found.errors[1].wavelengths) == 3


def test_distortion_is_split_by_surface():
    found = diagnose(CookeTriplet(), _spec(0.01, "max_distortion_pct"), optimize=False)
    error = found.errors[0]
    assert error.name == "distortion of the chief ray"
    ideal = 1000 * 50 * 0.36397  # f tan(20 deg) in um
    assert abs(error.size) / ideal * 100 == pytest.approx(
        found.report.worst.value, rel=0.01
    )


def test_lateral_color_is_split_by_surface():
    found = diagnose(CookeTriplet(), _spec(0.1, "lateral_color_um"), optimize=False)
    error = found.errors[0]
    assert error.name == "lateral color of the chief ray"
    assert error.size == pytest.approx(found.report.worst.value, rel=1e-3)


def test_a_missed_length_still_shows_the_largest_blur():
    spec = LensSpec(efl=50, fno=5, hfov=20, max_ttl=40)
    found = diagnose(CookeTriplet(), spec, optimize=False)
    assert found.report.worst.requirement.metric == "ttl_mm"
    assert found.errors[0].field == (0.0, 0.7)


def test_more_dispersion_shows_as_color():
    def color(lens):
        parts = diagnose(lens, _spec(5.0), optimize=False).errors[-1].parts
        return sum(p.share for p in parts if p.name in ("lateral color", "axial color"))

    lens = CookeTriplet()
    glass = lens.surfaces[1].material_post
    lens.updater.set_material(OffsetMaterial(glass, 0.0, -15.0), 1)
    assert color(CookeTriplet()) < 0.1
    assert color(lens) > 0.5


def test_strain_names_the_surfaces_in_the_text():
    found = diagnose(CookeTriplet(), _spec(10.0), optimize=False)
    steepest = max(found.strain, key=lambda s: s.incidence)
    assert steepest.surface == 3
    assert f"surface 3 {steepest.incidence:.0f} deg" in str(found)
    # Each surface adds far more than the blur that is left.
    assert max(s.blur for s in found.strain) > 10 * found.errors[0].size


# -- what stops the optimizer --------------------------------------------------


def test_a_variable_at_its_bound_is_stuck():
    lens = _refocus(CookeTriplet(), 1.0)
    gap = float(be.to_numpy(lens.surfaces[LAST_GAP].thickness).ravel()[0])
    problem = _problem(lens, LAST_GAP, min_val=gap - 0.2)
    found = diagnose(lens, _spec(), problem)
    trial = found.run.stuck[0]
    assert trial.name == f"thickness 6 at its minimum of {gap - 0.2:.4g}"
    assert trial.gain > 0.5
    assert trial.value < found.run.value
    assert "STUCK     thickness 6 at its minimum" in str(found)


def _limited(kind):
    lens = _refocus(CookeTriplet(), -1.0)
    problem = _problem(lens, LAST_GAP)
    limit = {"max_val": 59.4, "input_data": {"optic": lens}}
    if kind == "operand":
        problem.add_operand("total_track", weight=10, **limit)
    else:
        problem.add_constraint("total_track", **limit)
    return lens, problem


@pytest.mark.parametrize("kind", ["operand", "constraint"])
def test_a_limit_on_the_length_is_stuck(kind):
    lens, problem = _limited(kind)
    found = diagnose(lens, _spec(), problem)
    assert [t.name for t in found.run.stuck] == ["total track at its maximum of 59.4"]
    assert found.run.stuck[0].gain > 0.2
    assert problem.operands.operands[-1].max_val in (None, 59.4)  # not moved


def test_no_limit_in_the_way():
    lens = CookeTriplet()
    found = diagnose(lens, _spec(5.0), _problem(lens, LAST_GAP))
    assert found.run.stuck == ()
    assert "no limit is in the way" in str(found)


# -- what still helps ----------------------------------------------------------


@pytest.mark.parametrize("surface", [3, 4])
def test_the_conic_that_was_changed_is_the_best_lever(surface):
    lens = CookeTriplet()
    lens.updater.set_conic(1.0, surface)
    found = diagnose(lens, _spec(), _problem(lens, LAST_GAP))
    best = found.run.freed[0]
    assert best.name == f"conic {surface}"
    assert best.gain > 0.5
    # It goes back to about the sphere that it was.
    assert abs(float(best.detail.split(" to ")[1])) < 0.2
    assert best.value < found.run.value
    text = " ".join(str(found).split())
    assert f"free conic {surface} (1 to " in text


def test_a_glass_with_the_wrong_dispersion_is_a_lever():
    lens = CookeTriplet()
    waves = (0.48, 0.55, 0.65)
    # Too much dispersion for the crown lens in front.
    lens.updater.set_material(AbbeMaterial(1.6204, 48.0), 1)
    lens.updater.update_paraxial()
    problem = _problem(lens, LAST_GAP, wavelengths=waves)
    found = diagnose(lens, _spec(wavelength="all"), problem)
    glass = {t.name: t for t in found.run.freed}["glass 1"]
    assert glass.gain > 0.2
    shift = re.search(r"Vd ([\d.]+) to ([\d.]+); closest", glass.detail)
    before, after = shift.groups()
    assert float(after) > float(before) + 2


def test_a_variable_without_effect_is_named():
    lens = CookeTriplet()
    problem = _problem(lens, LAST_GAP)
    # A tiny coefficient of the merit: the focal length does not see the image.
    problem.clear_operands()
    data = {"optic": lens}
    problem.add_operand("f2", target=52, input_data=data)
    problem.add_variable(lens, "radius", surface_number=1)
    found = diagnose(lens, _spec(5.0), problem, max_evaluations=4)
    assert "thickness 6" in found.run.idle


def test_the_default_problem_varies_radii_and_gaps():
    found = diagnose(CookeTriplet(), _spec(10.0), max_evaluations=40)
    assert found.run.evaluations < 120
    assert found.run.merit_after < found.run.merit_before
    names = [t.name for t in found.run.freed] + list(found.run.untested)
    assert not [n for n in names if n.startswith(("radius", "thickness"))]
    data = json.loads(json.dumps(found.to_dict(), allow_nan=False))
    assert data["run"]["leaders"] == list(found.run.leaders)
    assert "optic" not in data["run"]
    assert str(found).isascii()


def test_requirements_without_operand_are_noted():
    found = diagnose(
        CookeTriplet(), _spec(0.1, "lateral_color_um"), max_evaluations=1
    )
    assert "Judged but not optimized" in str(found)
    assert "Lateral color" in found.notes[-1]


# -- edges ---------------------------------------------------------------------


def test_a_lens_that_passes_needs_no_optimizer():
    found = diagnose(CookeTriplet(), _spec(100.0))
    assert found.report.passed
    assert found.run is None
    assert str(found).startswith("VERDICT   meets the spec. Smallest margin")


def test_an_incomplete_lens_is_reported():
    found = diagnose(Optic(), _spec())
    assert found.errors == ()
    assert "cannot be traced" in found.notes[0]
    json.dumps(found.to_dict(), allow_nan=False)


def test_a_lens_whose_rays_fail_is_reported():
    lens = CookeTriplet()
    lens.updater.set_radius(8.0, 1)
    lens.updater.update_paraxial()
    found = diagnose(lens, _spec())
    assert "cannot be measured" in str(found)
    assert any(note.startswith("OPTIMIZER: it cannot run") for note in found.notes)


def test_a_decentered_lens_has_causes_but_no_surfaces():
    lens = CookeTriplet()
    lens.surfaces[3].geometry.cs.y = be.array(0.1)
    found = diagnose(lens, _spec(10.0), optimize=False)
    assert found.errors[0].parts[0].surfaces is None
    assert "WHERE: no split by surface" in found.notes[0]
    assert "WHERE" not in _sections(str(found))


def test_wrong_arguments():
    lens = CookeTriplet()
    with pytest.raises(ValueError, match="at least 1"):
        diagnose(lens, _spec(), max_evaluations=0)
    with pytest.raises(ValueError, match="no variable of this lens"):
        diagnose(lens, _spec(), _problem(CookeTriplet(), LAST_GAP))


def test_a_glass_without_dispersion_shifts_its_index_only():
    lens = CookeTriplet()
    lens.updater.set_material(IdealMaterial(1.60), 1)
    found = diagnose(lens, _spec(5.0), _problem(lens, LAST_GAP))
    glass = {t.name: t for t in found.run.freed}.get("glass 1")
    if glass is not None:
        assert "Vd" not in glass.detail


def test_a_glass_table_without_the_visible_lines_is_no_lever():
    """Seen with US 5,251,063: silicon and germanium given at 3.4 to 5.2 um."""
    lens = CookeTriplet()
    glass = lens.surfaces[1].material_post
    waves = [0.48, 0.55, 0.65]
    indices = [float(be.to_numpy(glass.n(w)).ravel()[0]) for w in waves]
    lens.updater.set_material(DataMaterial.from_samples(waves, indices), 1)
    names = [p.name for p in fixed_parameters(lens, _problem(lens, 6))]
    assert "glass 1" not in names
    assert "glass 3" in names
