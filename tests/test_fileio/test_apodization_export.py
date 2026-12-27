"""The writers keep the pupil apodization, or warn that they do not write it."""

from __future__ import annotations

import math
import warnings

import pytest

import optiland.backend as be
from optiland.apodization import (
    CosineSquaredApodization,
    GaussianApodization,
    UniformApodization,
)
from optiland.fileio import (
    load_zemax_file,
    save_codev_file,
    save_oslo_file,
    save_zemax_file,
)
from optiland.optic import Optic
from tests.utils import assert_allclose

SAVERS = {".zmx": save_zemax_file, ".seq": save_codev_file, ".len": save_oslo_file}


def _singlet(apodization=None):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, radius=100, thickness=4, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2, radius=-100, thickness=95)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 5)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    lens.apodization = apodization
    return lens


def _save(lens, path):
    """Save a lens and return the messages of the warnings about apodization."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SAVERS[path.suffix](lens, str(path))
    return [str(w.message) for w in caught if "apodization" in str(w.message)]


def test_gaussian_apodization_survives_a_zmx_round_trip(set_test_backend, tmp_path):
    path = tmp_path / "lens.zmx"
    sigma = 0.4
    assert _save(_singlet(GaussianApodization(sigma)), path) == []

    # Zemax: the amplitude is exp(-G) at the rim, and the intensity its square.
    (line,) = [
        line
        for line in path.read_text(encoding="utf-16").splitlines()
        if line.startswith("GFAC")
    ]
    _, factor, kind = line.split()
    assert kind == "1"
    assert math.exp(-float(factor)) ** 2 == pytest.approx(
        math.exp(-1 / (2 * sigma**2)), rel=1e-12
    )

    loaded = load_zemax_file(str(path))
    rays = loaded.trace_generic(0.0, 0.0, 0.0, be.array([0.0, 0.5, 1.0]), 0.55)
    expected = [math.exp(-(rho**2) / (2 * sigma**2)) for rho in (0.0, 0.5, 1.0)]
    assert_allclose(rays.i / rays.i[0], expected)


@pytest.mark.parametrize(
    ("suffix", "apodization"),
    [
        (".zmx", CosineSquaredApodization()),
        (".seq", CosineSquaredApodization()),
        (".len", CosineSquaredApodization()),
        (".seq", GaussianApodization(0.4)),
        (".len", GaussianApodization(0.4)),
    ],
    ids=lambda value: value if isinstance(value, str) else type(value).__name__,
)
def test_apodization_that_is_not_written_warns(
    set_test_backend, tmp_path, suffix, apodization
):
    path = tmp_path / f"lens{suffix}"
    (message,) = _save(_singlet(apodization), path)
    assert type(apodization).__name__ in message
    assert suffix in message
    assert path.exists()


@pytest.mark.parametrize("suffix", list(SAVERS))
@pytest.mark.parametrize("apodization", [None, UniformApodization()])
def test_uniform_pupil_is_written_as_before(
    set_test_backend, tmp_path, suffix, apodization
):
    plain, path = tmp_path / f"plain{suffix}", tmp_path / f"lens{suffix}"
    _save(_singlet(), plain)
    assert _save(_singlet(apodization), path) == []
    assert path.read_bytes() == plain.read_bytes()
    assert b"GFAC" not in path.read_bytes().replace(b"\0", b"")
