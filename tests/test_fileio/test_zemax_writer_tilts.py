"""Place and direction of tilted and decentered surfaces in a saved .zmx file.

The files are read here by a small interpreter of the COORDBRK rule: order
flag 0 decenters, then tilts about x, the new y and the new z; flag 1 tilts
about z, the new y and the new x, then decenters. The thickness comes last,
along the new z.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.fileio import load_zemax_file, save_zemax_file
from optiland.optic import Optic
from tests.utils import assert_allclose

_COMPOUND = {"rx": 0.3, "ry": -0.2, "rz": 0.4}


def _turn(axis, angle):
    """Return the right-handed rotation about the axis 0, 1 or 2."""
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.eye(3)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    matrix[i, i] = matrix[j, j] = c
    matrix[i, j], matrix[j, i] = -s, s
    return matrix


def _records(path):
    """Return the type, thickness and parameters of each surface of a file."""
    records = []
    for line in path.read_text(encoding="utf-16").splitlines():
        words = line.split()
        if words[0] == "SURF":
            records.append({"thickness": 0.0, "parm": np.zeros(7)})
        elif records and words[0] == "TYPE":
            records[-1]["type"] = words[1]
        elif records and words[0] == "DISZ":
            records[-1]["thickness"] = float(words[1])
        elif records and words[0] == "PARM":
            records[-1]["parm"][int(words[1])] = float(words[2])
    return records


def _file_poses(records):
    """Return the vertex and rotation matrix of each surface that is no break."""
    origin, matrix, poses = np.zeros(3), np.eye(3), []
    for record in records:
        if record["type"] == "COORDBRK":
            _, dx, dy, tx, ty, tz, order = record["parm"]
            x, y, z = (_turn(i, math.radians(t)) for i, t in enumerate((tx, ty, tz)))
            decenter = np.array([dx, dy, 0.0])
            if order == 0:
                origin = origin + matrix @ decenter
                matrix = matrix @ x @ y @ z
            else:
                matrix = matrix @ z @ y @ x
                origin = origin + matrix @ decenter
        else:
            poses.append((origin, matrix))
        if math.isfinite(record["thickness"]):  # the first surface is at z = 0
            origin = origin + matrix @ np.array([0.0, 0.0, record["thickness"]])
    return poses


def _finish(optic):
    optic.set_aperture("EPD", 5.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _lens(**offsets):
    """A lens whose front surface is offset, with gaps of 10, 6 and 40 mm."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=math.inf)
    optic.surfaces.add(index=1, thickness=10.0, is_stop=True)
    optic.surfaces.add(index=2, radius=50, thickness=6.0, material="N-BK7", **offsets)
    optic.surfaces.add(index=3, radius=-40, thickness=40.0)
    optic.surfaces.add(index=4)
    return _finish(optic)


# x, y, z, rx, ry, rz of each surface behind the object.
_THREE_MIRRORS = [
    (0.0, 0.0, 0.0, 0.10, 0.00, 0.00),
    (0.0, -30.0, -150.0, 0.25, 0.05, 0.00),
    (5.0, -90.0, 20.0, -0.15, 0.10, 0.30),
    (12.0, -60.0, -200.0, 0.40, -0.20, 0.10),
]


def _three_mirrors():
    optic = Optic()
    optic.surfaces.add(index=0, z=-math.inf)
    names = ("x", "y", "z", "rx", "ry", "rz")
    for i, pose in enumerate(_THREE_MIRRORS, start=1):
        shape = {} if i == 4 else {"radius": -400.0, "material": "mirror"}
        optic.surfaces.add(
            index=i, is_stop=i == 1, **shape, **dict(zip(names, pose, strict=True))
        )
    return _finish(optic)


def _saved(optic, tmp_path):
    path = tmp_path / "tilted.zmx"
    save_zemax_file(optic, str(path))
    return path


@pytest.mark.parametrize(
    "offsets",
    [
        {},
        {"dx": 1.0, "dy": -2.0},
        {"rx": 0.1},
        {"ry": math.pi / 4, "dy": 1.0},
        {"dx": 1.0, "dy": -2.0, **_COMPOUND},
    ],
    ids=["centered", "decenter", "tilt", "tilt and decenter", "compound"],
)
def test_only_the_offset_surface_moves(offsets, tmp_path, set_test_backend):
    poses = _file_poses(_records(_saved(_lens(**offsets), tmp_path)))

    # Optiland tilts about the fixed x, y and z axes, in this order.
    tilt = (
        _turn(2, offsets.get("rz", 0.0))
        @ _turn(1, offsets.get("ry", 0.0))
        @ _turn(0, offsets.get("rx", 0.0))
    )
    front = [offsets.get("dx", 0.0), offsets.get("dy", 0.0), 10.0]
    vertices = [[0, 0, 0], front, [0, 0, 16.0], [0, 0, 56.0]]
    matrices = [np.eye(3), tilt, np.eye(3), np.eye(3)]
    assert len(poses) == 5
    for (origin, matrix), vertex, expected in zip(
        poses[1:], vertices, matrices, strict=True
    ):
        assert_allclose(origin, vertex, atol=1e-5)
        assert_allclose(matrix, expected, atol=1e-6)


def test_mirrors_placed_by_absolute_position(tmp_path, set_test_backend):
    poses = _file_poses(_records(_saved(_three_mirrors(), tmp_path)))

    assert len(poses) == 5
    for (origin, matrix), (x, y, z, rx, ry, rz) in zip(
        poses[1:], _THREE_MIRRORS, strict=True
    ):
        assert_allclose(origin, [x, y, z], atol=1e-4)
        assert_allclose(matrix, _turn(2, rz) @ _turn(1, ry) @ _turn(0, rx), atol=1e-6)


def test_tilts_of_a_reference_system_are_written(tmp_path, set_test_backend):
    optic = _lens()
    cs = optic.surfaces[2].geometry.cs
    cs.z, cs.rx = 0.0, 0.1
    cs.reference_cs = CoordinateSystem(y=1.0, z=10.0, ry=0.2)

    poses = _file_poses(_records(_saved(optic, tmp_path)))

    assert_allclose(poses[2][0], [0.0, 1.0, 10.0], atol=1e-5)
    assert_allclose(poses[2][1], _turn(1, 0.2) @ _turn(0, 0.1), atol=1e-6)
    assert_allclose(poses[3][0], [0.0, 0.0, 16.0], atol=1e-5)


def test_file_ends_with_a_tilted_image_surface(tmp_path, set_test_backend):
    records = _records(_saved(_three_mirrors(), tmp_path))
    assert records[-2]["type"] == "COORDBRK"
    assert records[-1]["type"] == "STANDARD"


def test_tilt_of_an_object_at_infinity_writes_no_break(tmp_path, set_test_backend):
    optic = _lens()
    optic.surfaces[0].geometry.cs.rx = 0.1
    records = _records(_saved(optic, tmp_path))
    assert [record["type"] for record in records] == ["STANDARD"] * 5
    assert records[0]["thickness"] == math.inf


@pytest.mark.parametrize("offsets", [{"dx": 0.5, "dy": 1.0}, {"rx": 0.1}, {"ry": -0.2}])
def test_rays_are_the_same_after_a_reload(offsets, tmp_path, set_test_backend):
    optic = _lens(**offsets)
    reloaded = load_zemax_file(str(_saved(optic, tmp_path)))
    for px, py in ((0.0, 0.0), (0.7, 0.0), (0.0, -1.0)):
        before = optic.trace_generic(0.0, 0.0, px, py, 0.55)
        after = reloaded.trace_generic(0.0, 0.0, px, py, 0.55)
        for name in ("x", "y", "L", "M"):
            assert_allclose(
                be.to_numpy(getattr(after, name)),
                be.to_numpy(getattr(before, name)),
                atol=1e-5,
            )
