"""Order of the tilts and decenters of a Zemax coordinate break.

Order flag 0 decenters, then tilts about x, the new y and the new z. Order
flag 1 tilts about z, the new y and the new x, then decenters. So a break is
undone by one with the opposite values and the other flag.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file
from tests.utils import assert_allclose

_HEADER = """VERS 1
MODE SEQ
UNIT MM X W X CM MR CPMM
ENPD 5
FTYP 0 0 1 1 0 0 0
WAVM 1 0.55 1
PWAV 1
XFLN 0
YFLN 0
SURF 0
  TYPE STANDARD
  CURV 0
  DISZ INFINITY
SURF 1
  TYPE STANDARD
  STOP
  CURV 0
  DISZ 10
"""

_COMPOUND = (2.0, 3.0, 30.0, 20.0, 10.0)


def _load(tmp_path, *surfaces):
    """Load a file whose surfaces are ``(break values or None, thickness)``."""
    text = _HEADER
    for index, (values, thickness) in enumerate(surfaces, start=2):
        kind = "STANDARD" if values is None else "COORDBRK"
        text += f"SURF {index}\n  TYPE {kind}\n  CURV 0\n  DISZ {thickness}\n"
        for number, value in enumerate(values or (), start=1):
            text += f"  PARM {number} {value}\n"
    path = tmp_path / "break.zmx"
    path.write_text(text, encoding="utf-8")
    return load_zemax_file(str(path))


def _pose(optic, index):
    """Return the vertex and the rotation matrix of a surface."""
    origin, matrix = optic.surfaces[index].geometry.cs.get_effective_transform()
    return be.to_numpy(origin).ravel(), be.to_numpy(matrix)


def _turn(axis, degrees):
    """Return the right-handed rotation about the axis 0, 1 or 2."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    matrix = np.eye(3)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    matrix[i, i] = matrix[j, j] = c
    matrix[i, j], matrix[j, i] = -s, s
    return matrix


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize(
    "values", [_COMPOUND, (0.0, 0.0, 30.0, 20.0, 0.0), (1.0, 0.0, 90.0, 90.0, 0.0)]
)
def test_break_places_the_next_surfaces(tmp_path, set_test_backend, values, order):
    dx, dy, tx, ty, tz = values
    x, y, z = _turn(0, tx), _turn(1, ty), _turn(2, tz)
    decenter = np.array([dx, dy, 0.0])
    if order == 0:
        matrix, shift = x @ y @ z, decenter
    else:
        matrix = z @ y @ x
        shift = matrix @ decenter

    optic = _load(tmp_path, ((*values, order), 4), (None, 7), (None, 0))

    for index, distance in ((2, 4.0), (3, 11.0)):
        vertex, rotation = _pose(optic, index)
        expected = np.array([0, 0, 10.0]) + shift + matrix @ np.array([0, 0, distance])
        assert_allclose(vertex, expected, atol=1e-5)
        assert_allclose(rotation, matrix, atol=1e-5)


@pytest.mark.parametrize("order", [0, 1])
def test_opposite_break_with_the_other_order_returns(tmp_path, set_test_backend, order):
    back = tuple(-value for value in _COMPOUND)
    optic = _load(
        tmp_path,
        ((*_COMPOUND, order), 0),
        (None, 0),
        ((*back, 1 - order), 6),
        (None, 0),
    )

    vertex, rotation = _pose(optic, 3)
    assert_allclose(vertex, [0.0, 0.0, 16.0], atol=1e-5)
    assert_allclose(rotation, np.eye(3), atol=1e-5)


def test_ray_meets_the_surface_behind_two_tilts(tmp_path, set_test_backend):
    # The axis ray stays on x = y = 0, so it meets the plane with the normal n
    # through the vertex v at z = n.v / n_z.
    optic = _load(tmp_path, ((*_COMPOUND, 0), 4), (None, 0))
    normal = _turn(0, 30.0) @ _turn(1, 20.0) @ np.array([0, 0, 1.0])
    vertex = np.array([2.0, 3.0, 10.0]) + 4 * normal

    rays = optic.trace_generic(0.0, 0.0, 0.0, 0.0, 0.55)

    assert_allclose(rays.z, [normal @ vertex / normal[2]], atol=1e-5)
