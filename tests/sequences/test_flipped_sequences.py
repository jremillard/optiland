"""Named sequences follow their surfaces when the lens, or a part of it, is flipped."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic

from ..utils import assert_allclose

GLASS = IdealMaterial(1.5)
FLINT = IdealMaterial(1.7)
LENS = [
    (80, 4, GLASS),
    (-400, 5, "air"),
    (-45, 2, FLINT),
    (60, 20, "air"),
    (90, 6, GLASS),
    (-40, 30, "air"),
]
# Two reflections inside the second element.
GHOST = [0, 1, 2, 3, (4, "reflect"), (3, "reflect"), 4, 5, 6, 7]


def _build(surfaces) -> Optic:
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    for index, (radius, thickness, material) in enumerate(surfaces, 1):
        lens.surfaces.add(
            index=index,
            radius=radius,
            thickness=thickness,
            material=material,
            is_stop=index == 1,
        )
    lens.surfaces.add(index=len(surfaces) + 1)
    lens.set_aperture("EPD", 2.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _turned(surfaces, gap_behind):
    """The prescription read from the back, worked out without flip()."""
    gaps = [gap for _, gap, _ in surfaces[:-1]][::-1] + [gap_behind]
    media = [medium for _, _, medium in surfaces[:-1]][::-1] + ["air"]
    radii = [-radius for radius, _, _ in surfaces][::-1]
    return list(zip(radii, gaps, media, strict=True))


def _height(lens, name="ghost"):
    return lens.sequences[name].trace_generic(0, 0, 0, 1.0, 0.55).y


def _focal_length(lens):
    """From a ray close to the axis that enters parallel to it."""
    rays = lens.sequences["ghost"].trace_generic(0, 0, 0, 1e-4, 0.55)
    return -1e-4 * rays.N / rays.M


def test_ghost_follows_its_surfaces_through_a_flip(set_test_backend):
    lens = _build(LENS)
    sequence = lens.add_sequence("ghost", GHOST)
    height, focal_length = _height(lens), _focal_length(lens)

    lens.updater.flip()

    # The second element is still the second one from the back: surfaces 3 and 4.
    assert lens.sequences["ghost"] is sequence
    assert sequence.raw_steps == sequence.surfaces.raw_steps == GHOST
    by_hand = _build(_turned(LENS, 30))
    by_hand.add_sequence("ghost", GHOST)
    assert_allclose(_height(lens), _height(by_hand))
    # Light is reversible: the ghost has the same power from both ends.
    assert_allclose(_focal_length(lens), focal_length, rtol=1e-6)
    reloaded = Optic.from_dict(lens.to_dict())
    assert_allclose(_height(reloaded), _height(by_hand))

    lens.updater.flip()
    assert_allclose(_height(lens), height)


def test_ghost_between_two_elements_gets_the_new_surface_numbers(set_test_backend):
    lens = _build(LENS)
    steps = [0, 1, 2, [3, "reflect"], [2, "reflect"], 3, 4, 5, 6, 7]
    sequence = lens.add_sequence("ghost", steps)
    focal_length = _focal_length(lens)

    lens.updater.flip()

    turned = [0, 1, 2, 3, 4, (5, "reflect"), (4, "reflect"), 5, 6, 7]
    assert sequence.raw_steps == turned
    assert steps[3] == [3, "reflect"]  # the caller's list is not touched
    assert_allclose(_focal_length(lens), focal_length, rtol=1e-6)


def test_ghost_follows_a_flip_of_one_element(set_test_backend):
    lens = _build(LENS)
    lens.add_sequence("ghost", GHOST)
    lens.add_sequence("other", [0, 1, (2, "reflect"), (1, "reflect"), *range(2, 8)])

    lens.surfaces.flip(3, 5)

    by_hand = _build(LENS[:2] + _turned(LENS[2:4], 20) + LENS[4:])
    for name, sequence in lens.sequences.items():
        by_hand.add_sequence(name, sequence.raw_steps)
        assert_allclose(_height(lens, name), _height(by_hand, name))
    assert lens.sequences["ghost"].raw_steps == GHOST
    assert list(lens.sequences) == ["ghost", "other"]


def test_nominal_path_over_two_mirrors_follows_a_flip(set_test_backend):
    lens = _build([(-150, -40, "mirror"), (-90, 60, "mirror")])
    lens.add_sequence("nominal", [0, 1, 2, 3])
    lens.updater.flip()
    expected = lens.trace_generic(0, 0, 0, 1.0, 0.55).y
    assert_allclose(_height(lens, "nominal"), expected)


@pytest.mark.parametrize(
    ("steps", "segment"),
    [
        ([0, 1, (2, "reflect"), 1], None),  # leaves again at the front
        ([0, 1, 2, (3, "reflect"), (2, "reflect"), *range(3, 8)], (3, 5)),
        ([0, 1, 2, 3], None),  # ends in the glass of the second element
    ],
)
def test_path_without_counterpart_is_dropped(set_test_backend, steps, segment):
    lens = _build(LENS)
    lens.add_sequence("ghost", GHOST)
    lens.add_sequence("gone", steps)
    with pytest.warns(UserWarning, match="Dropped the sequence 'gone'"):
        lens.surfaces.flip(*(segment or ()))
    assert list(lens.sequences) == ["ghost"]
    assert_allclose(_height(Optic.from_dict(lens.to_dict())), _height(lens))


def test_set_steps_keeps_the_old_path_if_the_new_one_is_invalid(set_test_backend):
    lens = _build(LENS)
    sequence = lens.add_sequence("ghost", GHOST)
    height = _height(lens)
    with pytest.raises(ValueError, match="expects incident medium"):
        sequence.set_steps([0, 2, 3])
    assert sequence.raw_steps == GHOST
    assert_allclose(_height(lens), height)
