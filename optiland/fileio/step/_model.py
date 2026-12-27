"""STEP AP214 entities of a lens assembly: geometry, topology and products."""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.fileio.step._part21 import (
    DERIVED,
    FALSE,
    OMITTED,
    TRUE,
    Enum,
    Part21File,
    Raw,
    Ref,
    encode,
)
from optiland.fileio.step._profile import PlaneProfile, SphereProfile, SplineProfile

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland.fileio.step._bodies import Body, Face

_SCHEMA = "AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }"
_UNCERTAINTY = 1e-7
_Z = (0.0, 0.0, 1.0)
_X = (1.0, 0.0, 0.0)


class _Solid:
    """Boundary representation of one body of revolution about z.

    All seams and vertices lie in the half plane x > 0, y = 0.
    """

    def __init__(self, file: Part21File, body: Body) -> None:
        self._file = file
        self._radius = body.semi_diameter
        front_rim = self._circle_edge(self._radius, body.front.rim)
        rear_rim = self._circle_edge(self._radius, body.rear.rim)
        faces = [
            *self._optical_face(body.front, front_rim, is_rear=False),
            *self._optical_face(body.rear, rear_rim, is_rear=True),
            self._cylinder(body, front_rim, rear_rim),
        ]
        shell = file.add("CLOSED_SHELL", "", faces)
        self.ref = file.add("MANIFOLD_SOLID_BREP", body.name, shell)

    # Geometry

    def _point(self, x: float, z: float) -> Ref:
        return self._file.add("CARTESIAN_POINT", "", (float(x), 0.0, float(z)))

    def _frame(self, z: float) -> Ref:
        return add_frame(self._file, (0.0, 0.0, z), _Z, _X)

    def _line(self, x: float, z: float) -> Ref:
        direction = self._file.add("DIRECTION", "", _Z)
        vector = self._file.add("VECTOR", "", direction, 1.0)
        return self._file.add("LINE", "", self._point(x, z), vector)

    def _spline(self, profile: SplineProfile, vertex: float) -> Ref:
        points = [self._point(r, vertex + z) for r, z in profile.points]
        shape = (Enum("UNSPECIFIED"), FALSE, FALSE)
        knots = (
            profile.multiplicities,
            [float(k) for k in profile.knots],
            Enum("UNSPECIFIED"),
        )
        if profile.weights is None:
            return self._file.add(
                "B_SPLINE_CURVE_WITH_KNOTS", "", profile.degree, points, *shape, *knots
            )
        return self._file.add_complex(
            ("BOUNDED_CURVE",),
            ("B_SPLINE_CURVE", profile.degree, points, *shape),
            ("B_SPLINE_CURVE_WITH_KNOTS", *knots),
            ("CURVE",),
            ("GEOMETRIC_REPRESENTATION_ITEM",),
            ("RATIONAL_B_SPLINE_CURVE", [float(w) for w in profile.weights]),
            ("REPRESENTATION_ITEM", ""),
        )

    # Topology

    def _vertex(self, x: float, z: float) -> Ref:
        return self._file.add("VERTEX_POINT", "", self._point(x, z))

    def _circle_edge(self, radius: float, z: float) -> tuple[Ref, Ref]:
        """Return a full circle about the axis and its seam vertex."""
        vertex = self._vertex(radius, z)
        circle = self._file.add("CIRCLE", "", self._frame(z), radius)
        return self._file.add("EDGE_CURVE", "", vertex, vertex, circle, TRUE), vertex

    def _loop(self, *edges: tuple[Ref, bool]) -> Ref:
        oriented = [
            self._file.add("ORIENTED_EDGE", "", DERIVED, DERIVED, edge, forward)
            for edge, forward in edges
        ]
        return self._file.add("EDGE_LOOP", "", oriented)

    def _face(self, surface: Ref, same_sense: bool, *loops: Ref, name: str = "") -> Ref:
        """Return a face bounded by *loops*, the outer one first."""
        bounds = [
            self._file.add(
                "FACE_OUTER_BOUND" if i == 0 else "FACE_BOUND", "", loop, TRUE
            )
            for i, loop in enumerate(loops)
        ]
        return self._file.add("ADVANCED_FACE", name, bounds, surface, same_sense)

    def _optical_face(
        self, face: Face, rim: tuple[Ref, Ref], is_rear: bool
    ) -> list[Ref]:
        """Return the optical surface and, if it ends early, the flat ring."""
        file = self._file
        if face.edge >= self._radius:
            return [self._cap(face, rim, is_rear)]
        inner = self._circle_edge(face.edge, face.rim)
        ring = self._face(
            file.add("PLANE", "", self._frame(face.rim)),
            is_rear,
            self._loop((rim[0], is_rear)),
            self._loop((inner[0], not is_rear)),
        )
        return [self._cap(face, inner, is_rear), ring]

    def _cap(self, face: Face, rim: tuple[Ref, Ref], is_rear: bool) -> Ref:
        """Return the optical surface inside *rim*.

        The outward normal is +z on the rear face and -z on the front face.
        """
        file = self._file
        edge, rim_vertex = rim
        if isinstance(face.profile, PlaneProfile):
            surface = file.add("PLANE", "", self._frame(face.rim))
            loop = self._loop((edge, is_rear))
            return self._face(surface, is_rear, loop, name=face.name)

        if isinstance(face.profile, SphereProfile):
            radius = face.profile.radius
            center = self._frame(face.vertex + radius)
            surface = file.add("SPHERICAL_SURFACE", "", center, abs(radius))
            # The meridian must run from the vertex to +x, so its axis is -y for a
            # centre at +z and +y for a centre at -z.
            side = 1.0 if radius > 0 else -1.0
            meridian = add_frame(
                file,
                (0.0, 0.0, face.vertex + radius),
                (0.0, -side, 0.0),
                (0.0, 0.0, -side),
            )
            seam_curve = file.add("CIRCLE", "", meridian, abs(radius))
            # A sphere's normal points away from its centre.
            same_sense = (radius > 0) != is_rear
        else:
            seam_curve = self._spline(face.profile, face.vertex)
            axis = file.add(
                "AXIS1_PLACEMENT",
                "",
                file.add("CARTESIAN_POINT", "", (0.0, 0.0, face.vertex)),
                file.add("DIRECTION", "", _Z),
            )
            surface = file.add("SURFACE_OF_REVOLUTION", "", seam_curve, axis)
            # Turning a profile that leaves the axis gives a normal toward -z.
            same_sense = not is_rear
        apex = self._vertex(0.0, face.vertex)
        seam = file.add("EDGE_CURVE", "", apex, rim_vertex, seam_curve, TRUE)
        loop = self._loop((edge, is_rear), (seam, False), (seam, True))
        return self._face(surface, same_sense, loop, name=face.name)

    def _cylinder(
        self, body: Body, front: tuple[Ref, Ref], rear: tuple[Ref, Ref]
    ) -> Ref:
        file = self._file
        surface = file.add(
            "CYLINDRICAL_SURFACE", "", self._frame(body.front.rim), self._radius
        )
        line = self._line(self._radius, body.front.rim)
        seam = file.add("EDGE_CURVE", "", front[1], rear[1], line, TRUE)
        loop = self._loop(
            (front[0], True), (seam, True), (rear[0], False), (seam, False)
        )
        return self._face(surface, True, loop)


def add_frame(
    file: Part21File,
    origin: Sequence[float],
    axis: Sequence[float],
    x_direction: Sequence[float],
) -> Ref:
    """Add a coordinate frame with the given origin, z axis and x axis."""
    return file.add(
        "AXIS2_PLACEMENT_3D",
        "",
        file.add("CARTESIAN_POINT", "", [float(v) for v in origin]),
        file.add("DIRECTION", "", [float(v) for v in axis]),
        file.add("DIRECTION", "", [float(v) for v in x_direction]),
    )


class StepModel:
    """An assembly of glass bodies as a STEP AP214 file.

    Args:
        name: Name of the assembly.
        bodies: The glass bodies.
    """

    def __init__(self, name: str, bodies: Sequence[Body]) -> None:
        self._name = name
        self._file = Part21File()
        self._application = self._file.add(
            "APPLICATION_CONTEXT",
            "core data for automotive mechanical design processes",
        )
        self._file.add(
            "APPLICATION_PROTOCOL_DEFINITION",
            "international standard",
            "automotive_design",
            2000,
            self._application,
        )
        self._context = self._geometric_context()
        self._density_unit = self._gram_per_cubic_centimetre()
        origin = self._origin()
        targets = [
            add_frame(self._file, b.position, b.rotation[:, 2], b.rotation[:, 0])
            for b in bodies
        ]
        assembly = self._file.add(
            "SHAPE_REPRESENTATION", name, [origin, *targets], self._context
        )
        products = []
        root, product = self._product(name, "", assembly)
        products.append(product)
        for number, (body, target) in enumerate(zip(bodies, targets, strict=True), 1):
            products.append(self._part(body, target, number, assembly, root))
        self._file.add("PRODUCT_RELATED_PRODUCT_CATEGORY", "part", OMITTED, products)

    def text(self) -> str:
        """Return the contents of the STEP file."""
        return self._file.text(self._name, _SCHEMA)

    def _origin(self) -> Ref:
        return add_frame(self._file, (0.0, 0.0, 0.0), _Z, _X)

    def _geometric_context(self) -> Ref:
        file = self._file
        length = file.add_complex(
            ("LENGTH_UNIT",),
            ("NAMED_UNIT", DERIVED),
            ("SI_UNIT", Enum("MILLI"), Enum("METRE")),
        )
        angle = file.add_complex(
            ("NAMED_UNIT", DERIVED),
            ("PLANE_ANGLE_UNIT",),
            ("SI_UNIT", OMITTED, Enum("RADIAN")),
        )
        solid_angle = file.add_complex(
            ("NAMED_UNIT", DERIVED),
            ("SI_UNIT", OMITTED, Enum("STERADIAN")),
            ("SOLID_ANGLE_UNIT",),
        )
        uncertainty = file.add(
            "UNCERTAINTY_MEASURE_WITH_UNIT",
            Raw(f"LENGTH_MEASURE({_UNCERTAINTY:.1E})"),
            length,
            "distance_accuracy_value",
            "confusion accuracy",
        )
        return file.add_complex(
            ("GEOMETRIC_REPRESENTATION_CONTEXT", 3),
            ("GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT", [uncertainty]),
            ("GLOBAL_UNIT_ASSIGNED_CONTEXT", [length, angle, solid_angle]),
            ("REPRESENTATION_CONTEXT", "", "3D"),
        )

    def _product(
        self, name: str, description: str, representation: Ref
    ) -> tuple[Ref, Ref]:
        """Add a product with its shape. Return its definition and the product."""
        file = self._file
        context = file.add("PRODUCT_CONTEXT", "", self._application, "mechanical")
        product = file.add("PRODUCT", name, name, description, [context])
        formation = file.add("PRODUCT_DEFINITION_FORMATION", "", "", product)
        design = file.add(
            "PRODUCT_DEFINITION_CONTEXT", "part definition", self._application, "design"
        )
        definition = file.add("PRODUCT_DEFINITION", "design", "", formation, design)
        shape = file.add("PRODUCT_DEFINITION_SHAPE", "", "", definition)
        file.add("SHAPE_DEFINITION_REPRESENTATION", shape, representation)
        return definition, product

    def _add_material(self, body: Body, definition: Ref) -> None:
        """Attach the material name and density to a part.

        This is the form that CAD systems agreed on in the recommended practice
        "Material Identification and Density".
        """
        name = self._file.add(
            "DESCRIPTIVE_REPRESENTATION_ITEM", body.material, body.material
        )
        self._add_property("material name", name, definition)
        if body.density is not None:
            density = self._file.add(
                "MEASURE_REPRESENTATION_ITEM",
                "density measure",
                Raw(f"POSITIVE_RATIO_MEASURE({encode(float(body.density))})"),
                self._density_unit,
            )
            self._add_property("density", density, definition)

    def _add_property(self, name: str, item: Ref, definition: Ref) -> None:
        file = self._file
        prop = file.add("PROPERTY_DEFINITION", "material property", name, definition)
        value = file.add("REPRESENTATION", name, [item], self._context)
        file.add("PROPERTY_DEFINITION_REPRESENTATION", prop, value)

    def _gram_per_cubic_centimetre(self) -> Ref:
        file = self._file
        gram = file.add_complex(
            ("MASS_UNIT",),
            ("NAMED_UNIT", DERIVED),
            ("SI_UNIT", OMITTED, Enum("GRAM")),
        )
        centimetre = file.add_complex(
            ("LENGTH_UNIT",),
            ("NAMED_UNIT", DERIVED),
            ("SI_UNIT", Enum("CENTI"), Enum("METRE")),
        )
        elements = [
            file.add("DERIVED_UNIT_ELEMENT", unit, exponent)
            for unit, exponent in ((gram, 1.0), (centimetre, -3.0))
        ]
        return file.add("DERIVED_UNIT", elements)

    def _part(
        self, body: Body, target: Ref, number: int, assembly: Ref, root: Ref
    ) -> Ref:
        """Add one body as a part, placed at *target* in the assembly."""
        file = self._file
        name = body.name
        origin = self._origin()
        solid = _Solid(file, body)
        representation = file.add(
            "ADVANCED_BREP_SHAPE_REPRESENTATION",
            name,
            [origin, solid.ref],
            self._context,
        )
        definition, product = self._product(name, "", representation)
        self._add_material(body, definition)
        usage = file.add(
            "NEXT_ASSEMBLY_USAGE_OCCURRENCE",
            str(number),
            name,
            "",
            root,
            definition,
            OMITTED,
        )
        occurrence = file.add("PRODUCT_DEFINITION_SHAPE", "", "", usage)
        move = file.add("ITEM_DEFINED_TRANSFORMATION", "", "", origin, target)
        relationship = file.add_complex(
            ("REPRESENTATION_RELATIONSHIP", "", "", representation, assembly),
            ("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION", move),
            ("SHAPE_REPRESENTATION_RELATIONSHIP",),
        )
        file.add("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION", relationship, occurrence)
        return product
