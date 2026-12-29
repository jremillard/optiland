"""Tests for the STEP exporter.

The files are read back with the small Part 21 reader below, so the checks use
the numbers in the file and not the objects that wrote them.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pytest
from scipy.interpolate import BSpline

import optiland.backend as be
from optiland.fileio.step import StepWriter, save_step_file
from optiland.fileio.step._part21 import encode_real, encode_string
from optiland.materials import IdealMaterial, Material, MaterialAtConditions
from optiland.optic import Optic
from optiland.physical_apertures import (
    EllipticalAperture,
    OffsetRadialAperture,
    RadialAperture,
    RectangularAperture,
)
from optiland.samples.objectives import CookeTriplet, DoubleGauss, WideAngle170FOV
from optiland.samples.telescopes import HubbleTelescope

from ..utils import assert_allclose


class StepFile:
    """Minimal reader: entity text by id, with helpers to follow references."""

    def __init__(self, path):
        self.text = path.read_text(encoding="ascii")
        data = self.text.split("DATA;")[1].split("ENDSEC;")[0]
        self.entities = dict(re.findall(r"#(\d+)=(.*);", data))

    def ids(self, name):
        return [i for i, e in self.entities.items() if e.startswith(name + "(")]

    def refs(self, i):
        return re.findall(r"#(\d+)", self.entities[i])

    def numbers(self, i):
        body = re.sub(r"'[^']*'|#\d+", "", self.entities[i].split("(", 1)[1])
        return [float(v) for v in re.findall(r"[-+]?\d+\.\d*(?:E[-+]?\d+)?", body)]

    def origin(self, i):
        """Location of a placement."""
        return self.numbers(self.refs(i)[0])

    def part(self, number):
        """Ids of everything reachable from solid *number*."""
        found, stack = set(), [self.ids("MANIFOLD_SOLID_BREP")[number]]
        while stack:
            i = stack.pop()
            if i not in found:
                found.add(i)
                stack.extend(self.refs(i))
        return found

    def profile(self, i):
        """Evaluate a B-spline curve entity as rows of (r, z)."""
        entity = self.entities[i]
        rational = entity.startswith("(")
        points = re.search(r"\((#[#\d,]+)\)", entity).group(1)
        points = [self.numbers(p[1:]) for p in points.split(",")]
        mults, knots = re.search(
            r"KNOTS\((?:.*?\.F\.,\.F\.,)?\(([\d,]+)\),\(([^)]*)\)", entity
        ).groups()
        knots = np.repeat(
            [float(k) for k in knots.split(",")], [int(m) for m in mults.split(",")]
        )
        weights = np.ones(len(points))
        if rational:
            text = re.search(r"RATIONAL_B_SPLINE_CURVE\(\(([^)]*)\)", entity).group(1)
            weights = np.array([float(w) for w in text.split(",")])
        homogeneous = np.column_stack(
            [np.array(points)[:, [0, 2]], np.ones(len(points))]
        )
        curve = BSpline(
            knots, homogeneous * weights[:, None], len(knots) - len(points) - 1
        )(np.linspace(knots[0], knots[-1], 501))
        return curve[:, :2] / curve[:, 2:]


def make_lens(*rows, epd=10.0):
    """Build an optic from surface arguments, with the object at infinity."""
    lens = Optic()
    positioned = "z" in rows[0]
    lens.surfaces.add(
        index=0, **({"z": -be.inf} if positioned else {"thickness": be.inf})
    )
    for i, row in enumerate(rows, 1):
        lens.surfaces.add(index=i, is_stop=i == 1, **row)
    lens.surfaces.add(index=len(rows) + 1, **({"z": 100} if positioned else {}))
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.5876, is_primary=True)
    return lens


def make_singlet(front=None, rear=None, thickness=8.0, aperture=20.0):
    return make_lens(
        {
            "thickness": thickness,
            "material": "N-BK7",
            "aperture": aperture,
            **(front or {"radius": 50.0}),
        },
        {"thickness": 40.0, "aperture": aperture, **(rear or {"radius": -50.0})},
    )


def export(optic, tmp_path, **kwargs):
    path = tmp_path / "lens.step"
    save_step_file(optic, str(path), **kwargs)
    return StepFile(path)


def conic_sag(r, radius, conic=0.0):
    return r**2 / (radius * (1 + np.sqrt(1 - (1 + conic) * r**2 / radius**2)))


def test_singlet_dimensions(set_test_backend, tmp_path):
    step = export(make_singlet(), tmp_path, chamfers=0)

    spheres = [
        (step.origin(step.refs(i)[0])[2], step.numbers(i)[-1])
        for i in step.ids("SPHERICAL_SURFACE")
    ]
    assert_allclose(np.array(sorted(spheres)), np.array([[-42.0, 50.0], [50.0, 50.0]]))
    (cylinder,) = step.ids("CYLINDRICAL_SURFACE")
    assert_allclose(step.numbers(cylinder), [10.0])
    # Seam circles of the spheres have their radius, rim circles the lens's.
    rims = [
        step.origin(step.refs(i)[0])[2]
        for i in step.ids("CIRCLE")
        if step.numbers(i)[-1] == 10.0
    ]
    sag = conic_sag(10.0, 50.0)
    assert_allclose(sorted(rims), [sag, 8.0 - sag])


def test_file_structure(tmp_path):
    """Every reference resolves and every shell is closed and well oriented."""
    step = export(DoubleGauss(), tmp_path)

    assert step.text.startswith("ISO-10303-21;\nHEADER;")
    assert step.text.endswith("ENDSEC;\nEND-ISO-10303-21;\n")
    referenced = {r for i in step.entities for r in step.refs(i)}
    assert referenced <= set(step.entities)

    solids = step.ids("MANIFOLD_SOLID_BREP")
    assert len(solids) == 6  # four elements, two of them cemented doublets
    for number in range(len(solids)):
        uses = Counter()
        for i in step.part(number):
            if step.entities[i].startswith("ORIENTED_EDGE"):
                uses[step.refs(i)[0], step.entities[i][-3:-1]] += 1
        assert set(uses.values()) == {1}
        edges = {edge for edge, _ in uses}
        assert len(uses) == 2 * len(edges)
        assert {sense for _, sense in uses} == {"T.", "F."}


@pytest.mark.parametrize("chamfers", [0, 0.03])
def test_optical_faces_follow_their_rims_forwards(tmp_path, chamfers):
    """OpenCascade loses small aspheres whose rim circle is used backwards.

    Below a semi-diameter of 0.5 mm the face had no area, and the solid was open.
    """
    asphere = {"surface_type": "even_asphere", "coefficients": [0.0, 1.0]}
    lens = make_singlet(
        front={"radius": 0.6, **asphere},
        rear={"radius": -0.6, "surface_type": "even_asphere"},
        thickness=0.3,
        aperture=0.4,
    )
    step = export(lens, tmp_path, chamfers=chamfers)

    names = {"'surface_1'": -1.0, "'surface_2'": 1.0}  # outward direction along z
    for i in step.ids("ADVANCED_FACE"):
        name = step.entities[i].split("(")[1].split(",")[0]
        if name not in names:
            continue
        (loop,) = step.refs(step.refs(i)[0])
        rim = step.refs(loop)[0]
        assert step.entities[rim].endswith(".T.)")
        circle = step.refs(step.refs(rim)[0])[2]
        assert step.entities[circle].startswith("CIRCLE")
        axis = step.refs(step.refs(circle)[0])[1]
        assert step.numbers(axis) == [0.0, 0.0, names.pop(name)]
    assert not names


@pytest.mark.parametrize("conic", [-2.5, -1.0, -0.6, 1.5])
@pytest.mark.parametrize("radius", [30.0, -30.0])
def test_conic_is_exact(set_test_backend, tmp_path, radius, conic):
    lens = make_singlet(
        front={"radius": radius, "conic": conic}, rear={"radius": np.inf}
    )
    step = export(lens, tmp_path, chamfers=0)

    (surface,) = step.ids("SURFACE_OF_REVOLUTION")
    r, z = step.profile(step.refs(surface)[0]).T
    assert r[0] == 0.0
    assert_allclose(r[-1], 10.0)
    assert_allclose(z, conic_sag(r, radius, conic), atol=1e-13, rtol=0)


@pytest.mark.parametrize(
    "surface_type, coefficients, powers",
    [
        ("even_asphere", [1e-4, -1e-5, 2e-8, 1e-10], [2, 4, 6, 8]),
        ("odd_asphere", [1e-2, 0.0, -1e-4], [1, 2, 3]),
    ],
)
def test_asphere_is_within_tolerance(
    set_test_backend, tmp_path, surface_type, coefficients, powers
):
    front = {
        "radius": 30.0,
        "conic": -0.5,
        "surface_type": surface_type,
        "coefficients": coefficients,
    }
    step = export(make_singlet(front=front), tmp_path)

    (surface,) = step.ids("SURFACE_OF_REVOLUTION")
    r, z = step.profile(step.refs(surface)[0]).T
    expected = conic_sag(r, 30.0, -0.5)
    for coefficient, power in zip(coefficients, powers, strict=True):
        expected = expected + coefficient * r**power
    assert np.max(np.abs(z - expected)) <= 1.01e-6


def test_cemented_pieces_share_their_interface(tmp_path):
    doublet = make_lens(
        {"radius": 60.0, "thickness": 6.0, "material": "N-BK7", "aperture": 24.0},
        {"radius": -45.0, "thickness": 2.5, "material": "SF5", "aperture": 24.0},
        {"radius": -130.0, "thickness": 90.0, "aperture": 24.0},
    )
    step = export(doublet, tmp_path)

    names = [step.entities[i] for i in step.ids("PRODUCT")]
    assert "'lens_0'" in names[1]
    assert "'lens_0_0'" in names[2]
    assert "'lens_0_1'" in names[3]
    interface = []
    for number in (0, 1):
        interface += [
            i
            for i in step.part(number)
            if step.entities[i].startswith("SPHERICAL_SURFACE")
            and step.numbers(i)[-1] == 45.0
        ]
    centers = [step.origin(step.refs(i)[0])[2] for i in interface]
    assert_allclose(centers, [6.0 - 45.0, -45.0])  # each in the frame of its piece


def test_tilted_lens_is_placed_as_a_whole(set_test_backend, tmp_path):
    rx, ry = 0.2, -0.1
    axis = np.array([np.sin(ry) * np.cos(rx), -np.sin(rx), np.cos(ry) * np.cos(rx)])
    start = np.array([1.5, 3.0, 20.0])
    end = start + 4.0 * axis
    tilt = {"rx": rx, "ry": ry, "aperture": 16.0}
    lens = make_lens(
        {"radius": 40.0, "material": "SF11", **dict(zip("xyz", start)), **tilt},
        {"radius": -70.0, **dict(zip("xyz", end)), **tilt},
    )
    step = export(lens, tmp_path)

    (move,) = step.ids("ITEM_DEFINED_TRANSFORMATION")
    placement = step.refs(move)[1]
    location, z_direction, x_direction = step.refs(placement)
    assert_allclose(step.numbers(location), start)
    assert_allclose(step.numbers(z_direction), axis)
    assert_allclose(step.numbers(x_direction), [np.cos(ry), 0.0, -np.sin(ry)])


@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_cemented_lens_is_a_subassembly(tmp_path, direction):
    """Its frame is at the lowest vertex, and the pieces are placed in that frame."""
    rx, ry = 0.2, -0.1
    axis = np.array([np.sin(ry) * np.cos(rx), -np.sin(rx), np.cos(ry) * np.cos(rx)])
    start = np.array([1.5, 3.0, 20.0])
    rows = []
    for radius, depth, glass in (
        (60.0, 0.0, "N-BK7"),
        (-45.0, 6.0, "N-SF5"),
        (-130.0, 8.5, "air"),
    ):
        point = dict(zip("xyz", start + direction * depth * axis, strict=True))
        tilt = {"rx": rx, "ry": ry, "aperture": 24.0}
        rows.append({"radius": radius * direction, "material": glass, **point, **tilt})
    step = export(make_lens(*rows), tmp_path)

    # In the order of the file: both pieces in the lens, then the lens in the system.
    offsets = []
    for move in step.ids("ITEM_DEFINED_TRANSFORMATION"):
        target = step.refs(move)[1]
        offsets.append(step.origin(target))
        normal = step.numbers(step.refs(target)[1])
        assert_allclose(normal, axis if len(offsets) == 3 else [0, 0, 1], atol=1e-12)
    depths, base = ([0.0, 6.0], 0.0) if direction > 0 else ([2.5, 0.0], -8.5)
    expected = [[0, 0, depths[0]], [0, 0, depths[1]], start + base * axis]
    assert_allclose(np.array(offsets), np.array(expected), atol=1e-12)

    usages = [step.refs(i) for i in step.ids("NEXT_ASSEMBLY_USAGE_OCCURRENCE")]
    assert usages[0][0] == usages[1][0] == usages[2][1]  # pieces in the lens


def test_surface_that_cannot_reach_the_rim_gets_a_flat_ring(tmp_path):
    lens = make_lens(
        {"radius": 200.0, "thickness": 3.0, "material": "N-BK7", "aperture": 30.0},
        {"radius": 11.0, "thickness": 40.0, "aperture": 20.0},
    )
    step = export(lens, tmp_path)

    (ring,) = step.ids("PLANE")
    height = 3.0 + conic_sag(10.0, 11.0)
    assert_allclose(step.origin(step.refs(ring)[0])[2], height)
    assert len(step.ids("FACE_BOUND")) == 1


def cones(step):
    """Rows of (radius, z, half-angle, direction) for each chamfer."""
    rows = []
    for i in step.ids("CONICAL_SURFACE"):
        placement = step.refs(i)[0]
        z = step.origin(placement)[2]
        direction = step.numbers(step.refs(placement)[1])[2]
        rows.append((step.numbers(i)[-2], z, step.numbers(i)[-1], direction))
    return sorted(rows, key=lambda row: row[1])


@pytest.mark.parametrize("radius", [25.0, -25.0, np.inf])
@pytest.mark.parametrize("chamfers, width", [(None, 0.4), (0.25, 0.25)])
def test_chamfer_is_equally_inclined(
    set_test_backend, tmp_path, radius, chamfers, width
):
    lens = make_singlet(front={"radius": radius}, rear={"radius": -radius})
    step = export(lens, tmp_path, chamfers=chamfers)
    (cylinder,) = step.ids("CYLINDRICAL_SURFACE")
    assert_allclose(step.numbers(cylinder), [10.0])

    front, rear = cones(step)
    for (r, z, angle, direction), vertex, sign in ((front, 0, 1), (rear, 8, -1)):
        assert direction == sign
        assert_allclose(z, vertex + sign * conic_sag(r, radius), atol=1e-12)
        assert_allclose((10.0 - r) / math.sin(angle), width)
        # Both ends are equally far from the sharp corner.
        corner = vertex + sign * conic_sag(10.0, radius)
        side = z + sign * (10.0 - r) / math.tan(angle)
        assert_allclose(abs(side - corner), math.hypot(10.0 - r, z - corner))


def test_chamfer_width_by_surface(tmp_path):
    step = export(make_singlet(), tmp_path, chamfers={1: 0.0, 2: 0.3})
    ((r, _, angle, direction),) = cones(step)
    assert direction == -1
    assert_allclose((10.0 - r) / math.sin(angle), 0.3)


def test_cement_interface_has_no_chamfer(tmp_path):
    lens = DoubleGauss()
    step = export(lens, tmp_path)
    assert len(step.ids("CONICAL_SURFACE")) == 2 * 4  # four elements, six pieces
    with pytest.raises(ValueError, match="Surface 4 is not an outer surface"):
        export(lens, tmp_path, chamfers={4: 0.2})


@pytest.mark.parametrize("width, rings", [(0.4, 1), (3.0, 0)])
def test_chamfer_on_a_flat_ring(tmp_path, width, rings):
    """On a flat ring the chamfer is at 45 degrees, unless it takes the whole ring."""
    lens = make_lens(
        {"radius": 200.0, "thickness": 5.0, "material": "N-BK7", "aperture": 23.0},
        {"radius": 11.0, "thickness": 40.0, "aperture": 20.0},
    )
    step = export(lens, tmp_path, chamfers={1: 0, 2: width})
    ((r, z, angle, _),) = cones(step)
    assert len(step.ids("PLANE")) == rings
    if rings:
        assert_allclose(angle, math.pi / 4)
        assert_allclose(r, 11.5 - width / math.sqrt(2))
    else:
        assert r < 10.0
        assert_allclose(z, 5.0 + conic_sag(r, 11.0))


def test_no_room_for_a_chamfer(tmp_path):
    thin = make_singlet(thickness=2.2)  # leaves 0.18 mm at the edge
    with pytest.warns(UserWarning, match="no room for the default chamfer of 0.4"):
        step = export(thin, tmp_path)
    assert not step.ids("CONICAL_SURFACE")
    with pytest.raises(ValueError, match="no room for the requested chamfers"):
        export(thin, tmp_path, chamfers=0.4)


def test_default_diameter_follows_the_traced_beam(tmp_path):
    """Paraxial heights would make the front lens wider than its surfaces allow."""
    lens = WideAngle170FOV()
    step = export(lens, tmp_path)
    height = 0.0
    for field in lens.fields.get_field_coords():
        for wavelength in lens.wavelengths.get_wavelengths():
            lens.trace(*field, wavelength, num_rays=65, distribution="line_y")
            height = max(height, np.nanmax(np.abs(be.to_numpy(lens.surfaces.y)[1])))
    front_cylinder = step.ids("CYLINDRICAL_SURFACE")[0]
    assert_allclose(step.numbers(front_cylinder), [height])


def test_derived_semi_aperture_is_not_taken_as_a_size(tmp_path):
    lens, updated = CookeTriplet(), CookeTriplet()
    updated.updater.update_paraxial()
    first, second = export(lens, tmp_path), export(updated, tmp_path)
    sizes = [
        [step.numbers(i)[-1] for i in step.ids("CYLINDRICAL_SURFACE")]
        for step in (first, second)
    ]
    assert_allclose(sizes[0], sizes[1])


def test_elements_and_diameters(tmp_path):
    step = export(CookeTriplet(), tmp_path, elements=[2], diameters={2: 18.0})
    assert len(step.ids("MANIFOLD_SOLID_BREP")) == 1
    (cylinder,) = step.ids("CYLINDRICAL_SURFACE")
    assert_allclose(step.numbers(cylinder), [9.0])
    assert "'lens_2'" in step.entities[step.ids("PRODUCT")[1]]


def test_names_match_the_python_side(tmp_path):
    step = export(DoubleGauss(), tmp_path)
    products = [step.entities[i].split("'")[1] for i in step.ids("PRODUCT")]
    assert products == [
        "DoubleGauss",
        "lens_0",
        "lens_1",
        "lens_1_0",
        "lens_1_1",
        "lens_2",
        "lens_2_0",
        "lens_2_1",
        "lens_3",
    ]
    lens = DoubleGauss()
    for i in step.ids("ADVANCED_FACE"):
        name = step.entities[i].split("'")[1]
        surface = step.refs(i)[-1]
        if step.entities[surface].startswith("SPHERICAL_SURFACE"):
            radius = lens.surfaces[int(name.removeprefix("surface_"))].geometry.radius
            assert_allclose(step.numbers(surface)[-1], abs(float(radius)))

    named = make_singlet()
    named.name = "My lens"
    step = export(named, tmp_path)
    assert "'My lens'" in step.entities[step.ids("PRODUCT")[0]]


def part_names(step):
    return [step.entities[i].split("'")[1] for i in step.ids("PRODUCT")][1:]


def test_glass_name_becomes_the_part_name(tmp_path):
    lens = DoubleGauss()
    lens.surfaces[1].glass_name = "front"
    lens.surfaces[4].glass_name = "flint"
    names = ["front", "lens_1", "lens_1_0", "flint"]
    names += ["lens_2", "lens_2_0", "lens_2_1", "lens_3"]
    assert part_names(export(lens, tmp_path)) == names

    lens.updater.flip()
    names = ["lens_0", "lens_1", "lens_1_0", "lens_1_1"]
    names += ["lens_2", "flint", "lens_2_1", "front"]
    assert part_names(export(lens, tmp_path)) == names


def test_part_names_are_unique(tmp_path):
    lens = CookeTriplet()
    for index, name in {1: "crown", 3: "lens_2", 5: "crown"}.items():
        lens.surfaces[index].glass_name = name
    names = ["crown (lens_0)", "lens_2 (lens_1)", "crown (lens_2)"]
    assert part_names(export(lens, tmp_path)) == names


def _materials(step):
    """Material name and density in g/cm3 by part name, read from the properties."""
    found = {}
    for i in step.ids("PROPERTY_DEFINITION_REPRESENTATION"):
        prop, representation = step.refs(i)
        definition = step.refs(prop)[0]
        formation = step.refs(definition)[0]
        product = step.refs(formation)[0]
        part = step.entities[product].split("'")[1]
        item = step.refs(representation)[0]
        kind = step.entities[prop].split("'")[3]
        if kind == "density":
            value = step.numbers(item)[0]
            powers = {}
            for element in step.refs(step.refs(item)[0]):
                unit = step.entities[step.refs(element)[0]]
                powers["GRAM" if "GRAM" in unit else "CENTI"] = step.numbers(element)
            assert powers == {"GRAM": [1.0], "CENTI": [-3.0]}
        else:
            value = step.entities[item].split("'")[1]
        found.setdefault(part, {})[kind] = value
    return found


def test_material_and_density(tmp_path):
    materials = _materials(export(make_singlet(), tmp_path))
    assert materials == {"lens_0": {"material name": "N-BK7", "density": 2.51}}


def material_description(material, tmp_path):
    lens = make_singlet()
    lens.surfaces[1].material_post = material
    step = export(lens, tmp_path)
    (item,) = step.ids("DESCRIPTIVE_REPRESENTATION_ITEM")
    return step.entities[item].split("'")[3]


@pytest.mark.filterwarnings("ignore:Material 'F5'")
def test_material_description(tmp_path):
    for material, text in (
        (Material("N-BK7"), "SCHOTT N-BK7, glass code 517642"),
        (Material("F5", catalog="hikari"), "HIKARI F5, glass code 603381"),
        (Material("F5"), "F5, glass code 603380"),  # sold by several makers
        (Material("J-SF11"), "HIKARI J-SF11"),  # its file has no code
        (IdealMaterial(1.5), "n=1.5"),
        (Material("4786", catalog="hikari"), "HIKARI 4786"),
        (
            MaterialAtConditions(Material("N-BK7"), 40.0),
            "SCHOTT N-BK7, glass code 517642",
        ),
    ):
        assert material_description(material, tmp_path) == text


def test_material_without_density(tmp_path):
    lens = make_singlet()
    lens.surfaces.surfaces[1].material_post = IdealMaterial(1.5)
    materials = _materials(export(lens, tmp_path))
    assert materials == {"lens_0": {"material name": "n=1.5"}}


def reference_parts(step):
    """Placement (origin, z axis) and shape id of each part by name."""
    parts = {}
    for i in step.ids("NEXT_ASSEMBLY_USAGE_OCCURRENCE"):
        name = step.entities[i].split("'")[3]
        (occurrence,) = (
            k for k in step.ids("PRODUCT_DEFINITION_SHAPE") if step.refs(k) == [i]
        )
        (context,) = (
            k
            for k in step.ids("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION")
            if step.refs(k)[1] == occurrence
        )
        representation, _, move = step.refs(step.refs(context)[0])
        target = step.refs(move)[1]
        axis = step.numbers(step.refs(target)[1])
        parts[name] = (step.origin(target), axis, step.refs(representation)[1])
    return parts


def test_reference_geometry_is_off_by_default(tmp_path):
    assert "reference_geometry" not in export(CookeTriplet(), tmp_path).text


def test_reference_geometry(set_test_backend, tmp_path):
    lens = CookeTriplet()
    step = export(lens, tmp_path, reference_geometry=True)
    parts = reference_parts(step)
    assert list(parts) == [
        "lens_0",
        "lens_1",
        "lens_2",
        "stop",
        "image",
        "clear_apertures",
        "reference_geometry",
    ]

    heights = np.zeros(lens.surfaces.num_surfaces)
    for field in lens.fields.get_field_coords():
        for wavelength in lens.wavelengths.get_wavelengths():
            lens.trace(*field, wavelength, num_rays=65, distribution="line_y")
            y = np.abs(be.to_numpy(lens.surfaces.y))
            heights = np.maximum(heights, np.nanmax(y, axis=1))
    z = np.ravel(be.to_numpy(lens.surfaces.positions))

    for name, index in (("stop", lens.surfaces.stop_index), ("image", -1)):
        origin, axis, model = parts[name]
        assert_allclose(origin, [0.0, 0.0, z[index]], atol=1e-12)
        assert_allclose(axis, [0.0, 0.0, 1.0])
        (face,) = step.refs(step.refs(model)[0])
        loop = step.refs(step.refs(face)[0])[0]
        edge = step.refs(step.refs(loop)[0])[0]
        circle = step.refs(edge)[2]
        assert_allclose(step.numbers(circle)[-1], heights[index], rtol=1e-3)

    circles = {
        int(step.entities[i].split("'")[1].removeprefix("surface_")): i
        for i in step.refs(parts["clear_apertures"][2])
    }
    assert list(circles) == [1, 2, 3, 4, 5, 6]
    for index, i in circles.items():
        radius = step.numbers(i)[-1]
        assert_allclose(radius, heights[index], rtol=1e-3)
        bend = float(np.ravel(be.to_numpy(lens.surfaces[index].geometry.radius))[0])
        center = step.origin(step.refs(i)[0])
        height = z[index] + conic_sag(radius, bend)
        assert_allclose(center, [0.0, 0.0, height], atol=1e-9)


def test_reference_geometry_of_chosen_elements(tmp_path):
    step = export(CookeTriplet(), tmp_path, elements=[1], reference_geometry=True)
    circles = step.refs(reference_parts(step)["clear_apertures"][2])
    names = [step.entities[i].split("'")[1] for i in circles]
    assert names == ["surface_3", "surface_4"]


def test_image_without_a_beam_is_left_out(tmp_path, monkeypatch):
    lens = CookeTriplet()
    size = np.ones(lens.surfaces.num_surfaces)
    size[-1] = 0.0
    monkeypatch.setattr(
        "optiland.fileio.step._reference.beam_semi_diameters", lambda _: size
    )
    with pytest.warns(UserWarning, match="so the image is not in the STEP model"):
        step = export(lens, tmp_path, reference_geometry=True)
    assert "stop" in reference_parts(step)
    assert "image" not in reference_parts(step)


def test_export_keeps_the_last_trace(set_test_backend, tmp_path):
    lens = CookeTriplet()
    lens.trace(0, 1, 0.55, num_rays=9, distribution="line_y")
    before = be.to_numpy(lens.surfaces.y).copy()
    export(lens, tmp_path, reference_geometry=True)
    assert_allclose(lens.surfaces.y, before, rtol=0, atol=0)


def test_lens_without_a_field_type(tmp_path):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    lens.surfaces.add(index=1, radius=50, thickness=5, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2, radius=-50, thickness=40)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10.0)
    lens.wavelengths.add(0.55, is_primary=True)
    assert_allclose(cylinder_radii(export(lens, tmp_path)), [5.0], rtol=1e-6)


def cylinder_radii(step):
    return [step.numbers(i)[-1] for i in step.ids("CYLINDRICAL_SURFACE")]


def test_single_precision(set_test_backend, tmp_path):
    """The limits of the export are far below the rounding of float32."""
    precision = be.get_precision() if be.get_backend() == "torch" else 64
    if be.get_backend() == "torch":
        be.set_precision("float32")
    try:
        lens = make_singlet()
        step = export(lens, tmp_path)
        assert be.get_backend() != "torch" or be.get_precision() == 32
    finally:
        if be.get_backend() == "torch":
            be.set_precision(f"float{precision}")
    assert_allclose(cylinder_radii(step), [10.0], rtol=1e-6)
    assert len(step.ids("SPHERICAL_SURFACE")) == 2


@pytest.mark.parametrize("radius", [3.3, 5.0, 12.7])
def test_half_ball(set_test_backend, tmp_path, radius):
    lens = make_singlet(
        {"radius": radius}, {"radius": np.inf}, 2.0 * radius, 2.0 * radius
    )
    step = export(lens, tmp_path)
    assert_allclose(cylinder_radii(step), [radius])


def test_aperture_without_an_outer_limit_is_no_size(tmp_path):
    lens = CookeTriplet()
    expected = cylinder_radii(export(lens, tmp_path))
    for index in (1, 2):
        lens.surfaces[index].aperture = RadialAperture(r_max=np.inf)
    assert_allclose(cylinder_radii(export(lens, tmp_path)), expected)


@pytest.mark.parametrize(
    "aperture, radius",
    [
        (RectangularAperture(-8, 8, -6, 6), 10.0),
        (EllipticalAperture(9.0, 5.0), 9.0),
        (OffsetRadialAperture(r_max=5.0, r_min=0.0, offset_x=3.0), 8.0),
    ],
)
@pytest.mark.filterwarnings("ignore:The aperture of surface")
def test_round_lens_covers_the_aperture(tmp_path, aperture, radius):
    step = export(make_singlet(aperture=aperture), tmp_path)
    assert_allclose(cylinder_radii(step), [radius], rtol=1e-4)


def test_mirror_on_the_glass_is_rejected(tmp_path):
    glass = {"material": "N-BK7", "aperture": 20.0}
    lens = make_lens(
        {"radius": -50.0, "thickness": 4.0, **glass},
        {"radius": -60.0, "thickness": -4.0, "material": "mirror", "aperture": 20.0},
        {"radius": -50.0, "thickness": -40.0, "aperture": 20.0},
    )
    with pytest.raises(NotImplementedError, match="Surface 2 is a mirror"):
        export(lens, tmp_path)


@pytest.mark.filterwarnings("ignore:identify_elements")
def test_second_pass_through_a_lens_is_left_out(tmp_path):
    glass = {"material": "N-BK7", "aperture": 20.0}
    lens = make_lens(
        {"radius": 80.0, "thickness": 5.0, **glass},
        {"radius": -80.0, "thickness": 20.0, "aperture": 20.0},
        {"thickness": -20.0, "material": "mirror", "aperture": 20.0},
        {"radius": -80.0, "thickness": -5.0, **glass},
        {"radius": 80.0, "thickness": -40.0, "aperture": 20.0},
    )
    with pytest.warns(UserWarning, match="lens_1 is at the place of lens_0"):
        step = export(lens, tmp_path)
    assert part_names(step) == ["lens_0"]


def test_touching_lenses_that_overlap_warn(tmp_path):
    glass = {"material": "N-BK7", "aperture": 20.0}
    lens = make_lens(
        {"thickness": 5.0, **glass},
        {"radius": 50.0, "thickness": 0.0, "aperture": 20.0},
        {"radius": -50.0, "thickness": 5.0, **glass},
        {"thickness": 40.0, "aperture": 20.0},
    )
    with pytest.warns(UserWarning, match="lens_0 and lens_1 overlap"):
        export(lens, tmp_path)


def test_part_names_differ_from_the_other_names(tmp_path):
    lens = CookeTriplet()
    lens.surfaces[1].glass_name = "stop"
    lens.surfaces[3].glass_name = "CookeTriplet"
    names = ["stop (lens_0)", "CookeTriplet (lens_1)", "lens_2"]
    assert part_names(export(lens, tmp_path)) == names


def test_no_glass_left_at_the_edge(tmp_path):
    lens = make_singlet({"radius": 15.0}, {"radius": -15.0}, thickness=4.0)
    with pytest.raises(ValueError, match="surfaces 1 and 2 has no edge thickness"):
        export(lens, tmp_path)
    assert not (tmp_path / "lens.step").exists()


def test_wedged_lens_is_rejected(tmp_path):
    lens = make_lens(
        {"radius": 50.0, "z": 0.0, "material": "N-BK7", "aperture": 20.0},
        {"radius": -50.0, "z": 6.0, "rx": 0.01, "aperture": 20.0},
    )
    with pytest.raises(NotImplementedError, match="Surface 2 is tilted"):
        export(lens, tmp_path)


def test_freeform_surface_is_rejected(tmp_path):
    front = {"surface_type": "biconic", "radius_x": 50.0, "radius_y": 40.0}
    with pytest.raises(NotImplementedError, match="not rotationally symmetric"):
        export(make_singlet(front=front), tmp_path)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"elements": [3]}, "no lens element 3"),
        ({"diameters": {-1: 10.0}}, "no lens element -1"),
        ({"diameters": {0: 0.0}}, "must be positive"),
        ({"chamfers": {0: 0.1}}, "Surface 0 is not an outer surface"),
        ({"chamfers": -0.1}, "must be 0 or a positive number"),
    ],
)
def test_invalid_arguments(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        export(CookeTriplet(), tmp_path, **kwargs)


@pytest.mark.filterwarnings("ignore:identify_elements")
def test_optic_without_lenses(tmp_path):
    with pytest.raises(ValueError, match="no lens elements"):
        export(HubbleTelescope(), tmp_path)


def test_writer_returns_warnings(tmp_path):
    lens = make_singlet(aperture=RectangularAperture(-8, 8, -6, 6))
    messages = StepWriter().write(lens, str(tmp_path / "lens.step"))
    assert len(messages) == 2
    assert "not a plain circle" in messages[0]


def test_overlapping_neighbours_warn(tmp_path):
    lens = make_lens(
        {"thickness": 4.0, "material": "N-BK7", "aperture": 10.0},
        {"radius": 30.0, "thickness": 0.5, "aperture": 24.0},
        {"radius": 60.0, "thickness": 3.0, "material": "N-BK7", "aperture": 24.0},
        {"thickness": 50.0, "aperture": 24.0},
    )
    with pytest.warns(UserWarning, match="lens_0 and lens_1 overlap"):
        export(lens, tmp_path)


@pytest.mark.parametrize(
    "value, text",
    [(1.0, "1.0"), (-0.0, "0.0"), (1e-20, "1.E-20"), (2.5e30, "2.5E+30"), (0.1, "0.1")],
)
def test_encode_real(value, text):
    assert encode_real(value) == text
    assert math.isclose(float(text), value)


def test_encode_string():
    assert encode_string("it's 50\\50 \u00b5") == "'it''s 50\\\\50 \\X2\\00B5\\X0\\'"
