"""Tests for the extra data (XDAT) records of a .zmx surface."""

from __future__ import annotations

from optiland.fileio.zemax.model import ZemaxDataModel
from optiland.fileio.zemax.reader.parser import ZemaxDataParser
from optiland.fileio.zemax.writer.encoder import ZemaxFileEncoder


def _surface_lines(raw: dict) -> list[str]:
    lines = ZemaxFileEncoder(ZemaxDataModel(surfaces={0: raw})).encode()
    return [line.strip() for line in lines[lines.index("SURF 0") :]]


def test_extra_data_is_read_as_the_parameters_after_the_twelfth(tmp_path):
    path = tmp_path / "extra.zmx"
    path.write_text(
        "MODE SEQ\nENPD 1\nSURF 0\n  TYPE XPOLYNOM\n  CURV 0.0\n  PARM 1 7\n"
        '  XDAT 1 2.0E+0 0 0 1.0E+0 0.0E+0 0 ""\n  XDAT 3 -4.5E-1 1 0\n'
    )
    surface = ZemaxDataParser(str(path)).parse().surfaces[0]
    parameters = {k: v for k, v in surface.items() if k.startswith("param_")}
    assert parameters == {"param_0": 7.0, "param_12": 2.0, "param_14": -0.45}


def test_parameters_after_the_twelfth_are_written_as_extra_data():
    lines = _surface_lines(
        {"TYPE": "XPOLYNOM", "PARM_1": 7.0, "PARM_2": 0.0, "PARM_13": 1, "PARM_14": 0}
    )
    records = [line.split() for line in lines if line.startswith(("PARM", "XDAT"))]
    assert [r[:2] for r in records] == [["PARM", "1"], ["XDAT", "1"], ["XDAT", "2"]]
    assert [float(r[2]) for r in records] == [7.0, 1.0, 0.0]
    # OpticStudio's columns after the value: status, pickup surface, scale, offset.
    assert [float(v) for v in records[1][3:7]] == [0, 0, 1, 0]
