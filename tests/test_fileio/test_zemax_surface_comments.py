"""The comment of a Zemax surface (its ``COMM`` line) is kept on import.

The prescription is written for these tests.
"""

from __future__ import annotations

import pytest

from optiland.fileio import load_zemax_file

_HEADER = """VERS 140730
MODE SEQ
UNIT MM
ENPD 4
GCAT SCHOTT
FTYP 0 0 1 1 0 0 0
YFLN 0
WAVM 1 0.55 1
PWAV 1
"""

_OBJECT = ["TYPE STANDARD", "CURV 0", "DISZ INFINITY"]
_STOP = ["COMM my stop", "TYPE STANDARD", "STOP", "CURV 0", "DISZ 5"]
_BREAK = ["COMM tilt", "TYPE COORDBRK", "CURV 0", "PARM 3 10", "DISZ 0"]
_LENS = ["COMM LA1951-A, 1in", "TYPE STANDARD", "CURV 0.02", "DISZ 3", "GLAS N-BK7"]
_BACK = ["COMM", "TYPE STANDARD", "CURV 0", "DISZ 50"]
_IMAGE = ["TYPE STANDARD", "CURV 0", "DISZ 0"]


@pytest.mark.parametrize(
    "surfaces",
    [
        [_OBJECT, _STOP, _LENS, _BACK, _IMAGE],
        # A coordinate break is folded into the surfaces after it, and its own
        # comment goes with it. The others must stay on their surfaces.
        [_OBJECT, _STOP, _BREAK, _LENS, _BACK, _IMAGE],
    ],
    ids=["untilted", "coordinate_break"],
)
def test_surface_comments_are_imported(set_test_backend, tmp_path, surfaces):
    path = tmp_path / "comments.zmx"
    body = "".join(
        f"SURF {i}\n" + "".join(f"  {line}\n" for line in lines)
        for i, lines in enumerate(surfaces)
    )
    path.write_text(_HEADER + body, encoding="utf-8")

    optic = load_zemax_file(str(path))

    assert [surface.comment for surface in optic.surfaces] == [
        "",
        "my stop",
        "LA1951-A, 1in",
        "",
        "",
    ]
