"""The writers warn that they do not write coatings and surface scatter."""

from __future__ import annotations

import warnings

import pytest

import optiland.backend as be
from optiland.coatings import SimpleCoating
from optiland.fileio import save_codev_file, save_oslo_file, save_zemax_file
from optiland.optic import Optic
from optiland.scatter import LambertianBSDF

SAVERS = {".zmx": save_zemax_file, ".seq": save_codev_file}


def _singlet(front=None, back=None):
    """A lens with extra options for its two surfaces."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        radius=100,
        thickness=4,
        material="N-BK7",
        is_stop=True,
        **(front or {}),
    )
    lens.surfaces.add(index=2, radius=-100, thickness=95, **(back or {}))
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 5)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _save(lens, path):
    """Save a lens and return the messages of the warnings about coatings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SAVERS[path.suffix](lens, str(path))
    return [str(w.message) for w in caught if "oating" in str(w.message)]


@pytest.mark.parametrize("suffix", list(SAVERS))
def test_dropped_coatings_and_scatter_are_named_in_one_warning(
    set_test_backend, tmp_path, suffix
):
    plain, path = tmp_path / f"plain{suffix}", tmp_path / f"lens{suffix}"
    lens = _singlet(
        {"coating": SimpleCoating(0.7, 0.3)},
        {"coating": "fresnel", "bsdf": LambertianBSDF()},
    )

    (message,) = _save(lens, path)

    assert suffix in message
    assert "surface 1 (SimpleCoating)" in message
    assert "surface 2 (FresnelCoating and LambertianBSDF)" in message
    _save(_singlet(), plain)
    assert path.read_bytes() == plain.read_bytes()


@pytest.mark.parametrize("suffix", list(SAVERS))
def test_coated_mirror_warns(set_test_backend, tmp_path, suffix):
    mirror = Optic()
    mirror.surfaces.add(index=0, thickness=be.inf)
    mirror.surfaces.add(
        index=1,
        radius=-200,
        thickness=-100,
        material="mirror",
        is_stop=True,
        coating=SimpleCoating(0.0, 0.9),
    )
    mirror.surfaces.add(index=2)
    mirror.set_aperture("EPD", 5)
    mirror.fields.set_type("angle")
    mirror.fields.add(y=0)
    mirror.wavelengths.add(0.55, is_primary=True)

    (message,) = _save(mirror, tmp_path / f"mirror{suffix}")
    assert "surface 1 (SimpleCoating)" in message


@pytest.mark.parametrize("suffix", list(SAVERS))
def test_uncoated_lens_does_not_warn(set_test_backend, tmp_path, suffix):
    assert _save(_singlet(), tmp_path / f"lens{suffix}") == []


def test_oslo_writer_still_refuses_a_coating(set_test_backend, tmp_path):
    path = tmp_path / "lens.len"
    with pytest.raises(NotImplementedError, match="coatings"):
        save_oslo_file(_singlet({"coating": SimpleCoating(0.7, 0.3)}), str(path))
    assert not path.exists()
