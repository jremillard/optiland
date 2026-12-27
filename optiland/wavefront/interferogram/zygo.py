"""Reader for the binary phase maps of Zygo interferometers (MetroPro ``.dat``)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from os import PathLike

    from numpy.typing import NDArray

_MAGIC_NUMBERS = (0x881B036F, 0x881B0370, 0x881B0371)
# Stored values from here on mark a pixel without a phase.
_INVALID_PHASE = 2147483640
# Phase counts per fringe for each value of the header field phase_res.
_COUNTS_PER_FRINGE = {0: 4096, 1: 32768, 2: 131072}

# The header fields that the reader needs: byte offset and big-endian type.
_FIELDS = {
    "header_size": (6, "I"),
    "intensity_width": (52, "H"),
    "intensity_height": (54, "H"),
    "intensity_buckets": (56, "H"),
    "intensity_bytes": (60, "I"),
    "phase_width": (68, "H"),
    "phase_height": (70, "H"),
    "scale_factor": (164, "f"),
    "wavelength": (168, "f"),
    "obliquity_factor": (176, "f"),
    "lateral_resolution": (184, "f"),
    "phase_res": (218, "H"),
}
_MIN_HEADER = 220


@dataclass(frozen=True)
class ZygoData:
    """The contents of a Zygo data file.

    Attributes:
        height: The height map in mm, NaN where there is no phase. The first
            row has the smallest y, so y increases with the row index.
        intensity: The first intensity frame in camera counts, in the same
            orientation, or None if the file has none.
        pixel_size: The size of a pixel on the part in mm, or None if the
            instrument was not laterally calibrated.
        wavelength: The wavelength in um.
        scale_factor: The height per fringe in wavelengths, 0.5 for a surface
            tested in reflection.
    """

    height: NDArray[np.float64]
    intensity: NDArray[np.uint16] | None
    pixel_size: float | None
    wavelength: float
    scale_factor: float


def _matrix(content: bytes, offset: int, dtype: str, shape: tuple) -> NDArray:
    """Read a big-endian matrix and put its first row at the smallest y."""
    count = shape[0] * shape[1]
    if len(content) < offset + count * np.dtype(dtype).itemsize:
        raise ValueError("The Zygo file ends before its data does.")
    data = np.frombuffer(content, dtype=dtype, count=count, offset=offset)
    return data.reshape(shape)[::-1]


def read_zygo_dat(path: str | PathLike[str]) -> ZygoData:
    """Read a binary MetroPro data file (``.dat``).

    The height is phase * wavelength * scale_factor * obliquity_factor, with the
    phase in fringes.

    Args:
        path: The file.

    Returns:
        The height map with its calibration.

    Raises:
        ValueError: If the file is not a MetroPro data file, is cut short, or
            has no phase map.
    """
    content = Path(path).read_bytes()
    if (
        len(content) < _MIN_HEADER
        or struct.unpack_from(">I", content)[0] not in _MAGIC_NUMBERS
    ):
        raise ValueError(f"{path} is not a binary MetroPro data file.")
    header = {
        name: struct.unpack_from(f">{kind}", content, offset)[0]
        for name, (offset, kind) in _FIELDS.items()
    }
    shape = (header["phase_height"], header["phase_width"])
    if 0 in shape:
        raise ValueError(f"{path} has no phase map.")
    counts = _COUNTS_PER_FRINGE.get(header["phase_res"])
    if counts is None:
        raise ValueError(f"Unknown phase resolution {header['phase_res']} in {path}.")

    offset = header["header_size"]
    intensity = None
    frame = (header["intensity_height"], header["intensity_width"])
    if header["intensity_buckets"] and 0 not in frame:
        intensity = _matrix(content, offset, ">u2", frame).astype(np.uint16)
    raw = _matrix(content, offset + header["intensity_bytes"], ">i4", shape)

    mm_per_fringe = (
        header["wavelength"] * header["scale_factor"] * header["obliquity_factor"] * 1e3
    )
    height = np.where(raw < _INVALID_PHASE, raw * (mm_per_fringe / counts), np.nan)
    return ZygoData(
        height=height,
        intensity=intensity,
        pixel_size=header["lateral_resolution"] * 1e3 or None,
        wavelength=header["wavelength"] * 1e6,
        scale_factor=header["scale_factor"],
    )
