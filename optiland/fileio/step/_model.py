"""STEP AP214 entities of a lens assembly: geometry, topology and products."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple, TypeAlias

import numpy as np

from optiland.fileio.step._bodies import APERTURES_NAME, REFERENCE_NAME, Body, Lens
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
from optiland.fileio.step._reference import Circle, ReferenceGeometry, Sheet

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from optiland.fileio.step._bodies import Face

_SCHEMA = "AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }"
_UNCERTAINTY = 1e-7
_Z = (0.0, 0.0, 1.0)
_X = (1.0, 0.0, 0.0)


class _Rim(NamedTuple):
    """A circle about the z axis, with the vertex where it starts.

    The circle runs about +z on the rear side of a part and about -z on the front.
    """

    edge: Ref
    vertex: Ref
    radius: float
    z: float
    is_rear: bool

    def run(self, about_z: bool) -> tuple[Ref, bool]:
        """Return the edge for a loop that runs about +z, or about -z."""
        return self.edge, about_z == self.is_rear


class _Shape:
    """Faces and edges of a shape of revolution about z.

    All seams and vertices lie in the half plane x > 0, y = 0.
    """

    def __init__(self, file: Part21File) -> None:
        self._file = file

    # Geometry

    def _point(self, x: float, z: float) -> Ref:
        return self._file.add("CARTESIAN_POINT", "", (float(x), 0.0, float(z)))

    def _frame(self, z: float) -> Ref:
        return add_frame(self._file, (0.0, 0.0, z), _Z, _X)

    def _line(self, start: tuple[float, float], end: tuple[float, float]) -> Ref:
        """Return the line through two points given as (x, z)."""
        dx, dz = float(end[0] - start[0]), float(end[1] - start[1])
        length = math.hypot(dx, dz)
        direction = self._file.add("DIRECTION", "", (dx / length, 0.0, dz / length))
        vector = self._file.add("VECTOR", "", direction, 1.0)
        return self._file.add("LINE", "", self._point(*start), vector)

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

    def _circle_edge(self, radius: float, z: float, is_rear: bool) -> _Rim:
        """Return a full circle about the axis with its seam vertex.

        It runs the way the optical face needs it. OpenCascade loses a spline face
        with a radius below 0.5 mm if its rim has to be followed backwards.
        """
        vertex = self._vertex(radius, z)
        axis = _Z if is_rear else (0.0, 0.0, -1.0)
        frame = add_frame(self._file, (0.0, 0.0, z), axis, _X)
        circle = self._file.add("CIRCLE", "", frame, radius)
        edge = self._file.add("EDGE_CURVE", "", vertex, vertex, circle, TRUE)
        return _Rim(edge, vertex, radius, z, is_rear)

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

    def _cap(self, face: Face, rim: _Rim, is_rear: bool) -> Ref:
        """Return the optical surface inside *rim*.

        The outward normal is +z on the rear face and -z on the front face.
        """
        file = self._file
        if isinstance(face.profile, PlaneProfile):
            surface = file.add("PLANE", "", self._frame(face.rim))
            loop = self._loop(rim.run(is_rear))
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
        seam = file.add("EDGE_CURVE", "", apex, rim.vertex, seam_curve, TRUE)
        loop = self._loop(rim.run(is_rear), (seam, False), (seam, True))
        return self._face(surface, same_sense, loop, name=face.name)


class _Solid(_Shape):
    """Boundary representation of one piece of glass."""

    def __init__(self, file: Part21File, body: Body) -> None:
        super().__init__(file)
        self._radius = body.semi_diameter
        front_side = self._circle_edge(self._radius, body.front.side, is_rear=False)
        rear_side = self._circle_edge(self._radius, body.rear.side, is_rear=True)
        cylinder = file.add(
            "CYLINDRICAL_SURFACE", "", self._frame(body.front.side), self._radius
        )
        faces = [
            *self._end(body.front, front_side, is_rear=False),
            *self._end(body.rear, rear_side, is_rear=True),
            self._band(cylinder, front_side, rear_side),
        ]
        shell = file.add("CLOSED_SHELL", "", faces)
        self.ref = file.add("MANIFOLD_SOLID_BREP", body.name, shell)

    def _end(self, face: Face, side: _Rim, is_rear: bool) -> list[Ref]:
        """Return the faces from the axis out to *side*, the end of the cylinder.

        They are the optical surface, a flat ring if it ends early, and a chamfer.
        """
        faces = []
        rim = side
        if face.ring < self._radius:
            rim = self._circle_edge(face.ring, face.rim, is_rear)
            faces.append(self._chamfer(rim, side, is_rear))
        if face.edge < face.ring:
            inner = self._circle_edge(face.edge, face.rim, is_rear)
            ring = self._face(
                self._file.add("PLANE", "", self._frame(face.rim)),
                is_rear,
                self._loop(rim.run(is_rear)),
                self._loop(inner.run(not is_rear)),
            )
            faces.append(ring)
            rim = inner
        return [self._cap(face, rim, is_rear), *faces]

    def _chamfer(self, rim: _Rim, side: _Rim, is_rear: bool) -> Ref:
        """Return the cone from the end face at *rim* to the cylinder at *side*."""
        # The axis must point the way the cone gets wider.
        axis = (0.0, 0.0, -1.0) if is_rear else _Z
        angle = math.atan2(side.radius - rim.radius, abs(side.z - rim.z))
        frame = add_frame(self._file, (0.0, 0.0, rim.z), axis, _X)
        cone = self._file.add("CONICAL_SURFACE", "", frame, float(rim.radius), angle)
        return self._band(cone, *((side, rim) if is_rear else (rim, side)))

    def _band(self, surface: Ref, lower: _Rim, upper: _Rim) -> Ref:
        """Return the part of a cylinder or cone between two circles."""
        line = self._line((lower.radius, lower.z), (upper.radius, upper.z))
        seam = self._file.add("EDGE_CURVE", "", lower.vertex, upper.vertex, line, TRUE)
        loop = self._loop(
            lower.run(True), (seam, True), upper.run(False), (seam, False)
        )
        return self._face(surface, True, loop)


class _SheetModel(_Shape):
    """One optical surface without thickness."""

    def __init__(self, file: Part21File, face: Face) -> None:
        super().__init__(file)
        rim = self._circle_edge(face.edge, face.rim, is_rear=True)
        shell = file.add("OPEN_SHELL", "", [self._cap(face, rim, is_rear=True)])
        self.ref = file.add("SHELL_BASED_SURFACE_MODEL", face.name, [shell])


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


# What an assembly can hold. A list of circles becomes one wireframe part.
_Item: TypeAlias = "Lens | Body | ReferenceGeometry | Sheet | list[Circle]"


def _placement(item: _Item) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Return the position and rotation of the frame of *item*."""
    if isinstance(item, Lens):
        item = item.base
    if isinstance(item, Body | Sheet):
        return item.position, item.rotation
    return np.zeros(3), np.eye(3)  # reference geometry is in the global frame


class _Component(NamedTuple):
    """A part or an assembly in the file."""

    name: str
    definition: Ref
    representation: Ref
    origin: Ref


class StepModel:
    """An assembly of lenses as a STEP AP214 file.

    Args:
        name: Name of the assembly.
        lenses: The lenses.
        reference: Stop, image and clear apertures to add, if any.
    """

    def __init__(
        self,
        name: str,
        lenses: Sequence[Lens],
        reference: ReferenceGeometry | None = None,
    ) -> None:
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
        self._products: list[Ref] = []
        self._placements = 0
        children = lenses if reference is None else [*lenses, reference]
        self._assembly(name, children, np.zeros(3), np.eye(3))
        self._file.add(
            "PRODUCT_RELATED_PRODUCT_CATEGORY", "part", OMITTED, self._products
        )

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

    def _product(self, name: str, representation: Ref) -> Ref:
        """Add a product with its shape. Return its definition."""
        file = self._file
        context = file.add("PRODUCT_CONTEXT", "", self._application, "mechanical")
        product = file.add("PRODUCT", name, name, "", [context])
        self._products.append(product)
        formation = file.add("PRODUCT_DEFINITION_FORMATION", "", "", product)
        design = file.add(
            "PRODUCT_DEFINITION_CONTEXT", "part definition", self._application, "design"
        )
        definition = file.add("PRODUCT_DEFINITION", "design", "", formation, design)
        shape = file.add("PRODUCT_DEFINITION_SHAPE", "", "", definition)
        file.add("SHAPE_DEFINITION_REPRESENTATION", shape, representation)
        return definition

    def _add_material(self, body: Body, definition: Ref) -> None:
        """Attach the material name, description and density to a part.

        This is the form that CAD systems agreed on in the recommended practice
        "Material Identification and Density".
        """
        name = self._file.add(
            "DESCRIPTIVE_REPRESENTATION_ITEM",
            body.material,
            body.material_description,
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

    def _assembly(
        self,
        name: str,
        children: Sequence[_Item],
        position: NDArray[np.floating],
        rotation: NDArray[np.floating],
    ) -> _Component:
        """Add an assembly, such as the whole system or a cemented lens.

        Args:
            name: Name of the assembly.
            children: What it holds.
            position: Origin of its frame in the global frame.
            rotation: Rotation matrix from its frame to the global frame.
        """
        targets = []
        for child in children:
            child_position, child_rotation = _placement(child)
            turn = rotation.T @ child_rotation
            shift = rotation.T @ (child_position - position)
            targets.append(add_frame(self._file, shift, turn[:, 2], turn[:, 0]))
        origin = self._origin()
        representation = self._file.add(
            "SHAPE_REPRESENTATION", name, [origin, *targets], self._context
        )
        definition = self._product(name, representation)
        assembly = _Component(name, definition, representation, origin)
        for child, target in zip(children, targets, strict=True):
            self._place(self._component(child), assembly, target)
        return assembly

    def _component(self, item: _Item) -> _Component:
        """Add one entry of an assembly, as a part or as an assembly of its own."""
        if isinstance(item, Body):
            return self._part(item)
        if isinstance(item, Lens):
            if len(item.pieces) == 1:
                return self._part(item.pieces[0])
            return self._assembly(item.name, item.pieces, *_placement(item))
        if isinstance(item, ReferenceGeometry):
            children = [*item.sheets]
            if item.clear_apertures:
                children.append(item.clear_apertures)
            return self._assembly(REFERENCE_NAME, children, *_placement(item))
        if isinstance(item, Sheet):
            model = _SheetModel(self._file, item.face).ref
            return self._reference_part(
                item.name, "MANIFOLD_SURFACE_SHAPE_REPRESENTATION", model
            )
        circles = []
        for circle in item:
            axis, x_direction = circle.rotation[:, 2], circle.rotation[:, 0]
            frame = add_frame(self._file, circle.center, axis, x_direction)
            circles.append(self._file.add("CIRCLE", circle.name, frame, circle.radius))
        return self._reference_part(
            APERTURES_NAME,
            "GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION",
            self._file.add("GEOMETRIC_CURVE_SET", APERTURES_NAME, circles),
        )

    def _reference_part(self, name: str, kind: str, shape: Ref) -> _Component:
        """Add a part that is not glass, with a shape representation of type *kind*."""
        origin = self._origin()
        representation = self._file.add(kind, name, [origin, shape], self._context)
        definition = self._product(name, representation)
        return _Component(name, definition, representation, origin)

    def _part(self, body: Body) -> _Component:
        """Add one piece of glass as a part."""
        origin = self._origin()
        solid = _Solid(self._file, body)
        representation = self._file.add(
            "ADVANCED_BREP_SHAPE_REPRESENTATION",
            body.name,
            [origin, solid.ref],
            self._context,
        )
        definition = self._product(body.name, representation)
        self._add_material(body, definition)
        return _Component(body.name, definition, representation, origin)

    def _place(self, component: _Component, assembly: _Component, target: Ref) -> None:
        """Put *component* in *assembly*, with its origin at *target*."""
        file = self._file
        self._placements += 1
        usage = file.add(
            "NEXT_ASSEMBLY_USAGE_OCCURRENCE",
            str(self._placements),
            component.name,
            "",
            assembly.definition,
            component.definition,
            OMITTED,
        )
        occurrence = file.add("PRODUCT_DEFINITION_SHAPE", "", "", usage)
        move = file.add("ITEM_DEFINED_TRANSFORMATION", "", "", component.origin, target)
        relationship = file.add_complex(
            (
                "REPRESENTATION_RELATIONSHIP",
                "",
                "",
                component.representation,
                assembly.representation,
            ),
            ("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION", move),
            ("SHAPE_REPRESENTATION_RELATIONSHIP",),
        )
        file.add("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION", relationship, occurrence)
