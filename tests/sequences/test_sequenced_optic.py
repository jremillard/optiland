from __future__ import annotations

import copy

import pytest

import optiland.backend as be
from optiland.coatings import FresnelCoating, SimpleCoating, ThinFilmCoating
from optiland.materials.ideal import IdealMaterial
from optiland.optic import Optic
from optiland.rays import PolarizationState
from optiland.scatter import LambertianBSDF
from optiland.sequences.resolver import SequenceValidationError
from optiland.sequences.sequenced_optic import SequencedOptic

from ..utils import assert_allclose


def _build_optic():
    optic = Optic()
    optic.surfaces.add(index=0, thickness=100)
    optic.surfaces.add(
        index=1, thickness=10, material=IdealMaterial(n=1.5), is_stop=True
    )
    optic.surfaces.add(index=2, thickness=50)
    optic.surfaces.add(index=3)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.set_aperture("EPD", 10.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


class TestSequencedOpticConstruction:
    def test_add_sequence_returns_and_stores(self, set_test_backend):
        optic = _build_optic()
        seq = optic.add_sequence("fwd", steps=[0, 1, 2, 3])

        assert isinstance(seq, SequencedOptic)
        assert optic.sequences["fwd"] is seq
        assert len(seq.surfaces) == 4

    def test_invalid_sequence_raises_and_is_not_stored(self, set_test_backend):
        optic = _build_optic()
        with pytest.raises(SequenceValidationError):
            optic.add_sequence("bad", steps=[0, 2])

        assert "bad" not in optic.sequences

    def test_direct_construction(self, set_test_backend):
        optic = _build_optic()
        seq = SequencedOptic(optic, "direct", [0, 1, 2, 3])
        assert seq.base_optic is optic
        assert seq.name == "direct"


class TestSequencedOpticDelegation:
    """SequencedOptic delegates (not copies) aperture/fields/wavelengths/etc."""

    def test_delegated_properties_are_identical_objects(self, set_test_backend):
        optic = _build_optic()
        seq = optic.add_sequence("fwd", steps=[0, 1, 2, 3])

        assert seq.aperture is optic.aperture
        assert seq.fields is optic.fields
        assert seq.wavelengths is optic.wavelengths
        assert seq.apodization is optic.apodization
        assert seq.paraxial is optic.paraxial
        assert seq.polarization == optic.polarization
        assert seq.primary_wavelength == optic.primary_wavelength

    def test_editing_base_optic_field_is_visible_through_sequence(
        self, set_test_backend
    ):
        optic = _build_optic()
        seq = optic.add_sequence("fwd", steps=[0, 1, 2, 3])

        optic.fields.add(y=5.0)
        assert len(seq.fields.fields) == len(optic.fields.fields)

    def test_n_delegates_to_sequenced_surfaces(self, set_test_backend):
        optic = _build_optic()
        seq = optic.add_sequence("fwd", steps=[0, 1, 2, 3])
        assert_allclose(seq.n(0.55), seq.surfaces.n(0.55))
        assert_allclose(seq.n("primary"), seq.surfaces.n(0.55))


class TestSequencedOpticTrace:
    def test_forward_sequence_matches_base_optic_trace(self, set_test_backend):
        optic = _build_optic()
        optic.add_sequence("fwd", steps=[0, 1, 2, 3])

        base_rays = optic.trace(0, 0, 0.55, num_rays=6)
        # base_optic.trace() mutates optic.surfaces' record buffers, so trace
        # the sequence from a freshly built optic to keep the comparison clean.
        optic2 = _build_optic()
        seq2 = optic2.add_sequence("fwd", steps=[0, 1, 2, 3])
        seq_rays = seq2.trace(0, 0, 0.55, num_rays=6)

        assert_allclose(seq_rays.x, base_rays.x)
        assert_allclose(seq_rays.y, base_rays.y)
        assert_allclose(seq_rays.L, base_rays.L)
        assert_allclose(seq_rays.opd, base_rays.opd)

    def test_ghost_sequence_traces_without_raising(self, set_test_backend):
        optic = _build_optic()
        seq = optic.add_sequence(
            "ghost", steps=[0, 1, (2, "reflect"), (1, "reflect"), 2, 3]
        )
        rays = seq.trace(0, 0, 0.55, num_rays=6)

        assert be.size(rays.x) > 0
        assert seq.surfaces.x.shape[0] == 6

    def test_trace_does_not_mutate_base_optic_surfaces(self, set_test_backend):
        optic = _build_optic()
        seq = optic.add_sequence("fwd", steps=[0, 1, 2, 3])

        assert be.size(optic.surfaces[1].x) == 0
        seq.trace(0, 0, 0.55, num_rays=6)
        assert be.size(optic.surfaces[1].x) == 0
        assert be.size(seq.surfaces[1].x) > 0


class TestSequenceFollowsLaterEdits:
    """A sequence made before the lens was edited traces the edited lens."""

    GHOST = [0, 1, (2, "reflect"), (1, "reflect"), 2, 3]

    @staticmethod
    def _power(system):
        """The power of the axial ray, which the hexapolar pattern gives first."""
        return system.trace(0, 0, 0.55, num_rays=1).i[0]

    def test_scalar_coating(self, set_test_backend):
        optic = _build_optic()
        ghost = optic.add_sequence("ghost", self.GHOST)
        assert_allclose(self._power(ghost), 1.0)

        optic.surfaces[1].interaction_model.coating = SimpleCoating(0.5, 0.25)
        assert_allclose(self._power(ghost), 0.5 * 0.25)  # through 1, back at 1

        optic.surfaces[1].interaction_model.coating = None
        assert_allclose(self._power(ghost), 1.0)

    def test_thin_lens_focal_length(self, set_test_backend):
        optic = Optic()
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(
            index=1, surface_type="paraxial", f=50, thickness=10, is_stop=True
        )
        optic.surfaces.add(index=2)
        optic.fields.set_type("angle")
        optic.fields.add(y=0)
        optic.set_aperture("EPD", 4.0)
        optic.wavelengths.add(0.55, is_primary=True)
        seq = optic.add_sequence("same", [0, 1, 2])
        assert_allclose(seq.trace_generic(0, 0, 0, 1, 0.55).y, 2 * (1 - 10 / 50))

        optic.surfaces[1].interaction_model.f = be.array(20.0)
        assert_allclose(seq.trace_generic(0, 0, 0, 1, 0.55).y, 2 * (1 - 10 / 20))

    def test_glass_behind_a_fresnel_coating(self, set_test_backend):
        optic = _build_optic()
        optic.surfaces.set_fresnel_coatings()
        optic.updater.set_polarization(PolarizationState(is_polarized=False))
        ghost = optic.add_sequence("ghost", self.GHOST)

        for index in (1.5, 1.9):
            optic.updater.set_material(IdealMaterial(index), 1)
            reflectance = ((index - 1) / (index + 1)) ** 2
            expected = (1 - reflectance) ** 2 * reflectance**2
            assert_allclose(self._power(ghost), expected)

    def test_layer_thickness_and_added_layer(self, set_test_backend):
        """A quarter wave of index m on glass n reflects ((n - m^2) / (n + m^2))^2."""
        optic = _build_optic()
        air, glass = optic.surfaces[1].material_pre, optic.surfaces[1].material_post
        coating = ThinFilmCoating(air, glass)
        optic.surfaces[1].interaction_model.coating = coating
        optic.updater.set_polarization(PolarizationState(is_polarized=False))
        seq = optic.add_sequence("same", [0, 1, 2, 3])
        assert_allclose(self._power(seq), 1 - 0.2**2)

        quarter_wave_um = 0.55 / (4 * 1.38)
        coating.stack.add_layer_nm(IdealMaterial(1.38), 2000 * quarter_wave_um)
        assert_allclose(self._power(seq), 1 - 0.2**2)  # a half wave does nothing

        coating.stack.layers[0].update_thickness(quarter_wave_um)
        amplitude = (1.5 - 1.38**2) / (1.5 + 1.38**2)
        assert_allclose(self._power(seq), 1 - amplitude**2)

    def test_replaced_interaction_model(self, set_test_backend):
        optic = _build_optic()
        ghost = optic.add_sequence("ghost", self.GHOST)
        base = optic.surfaces[2]
        base.interaction_model = type(base.interaction_model)(
            base, is_reflective=False, coating=SimpleCoating(0.5, 0.25)
        )
        assert_allclose(self._power(ghost), 0.25 * 0.5)  # back at 2, then through

    def test_coating_set_on_one_step_stays(self, set_test_backend):
        optic = _build_optic()
        optic.surfaces.set_fresnel_coatings()
        ghost = optic.add_sequence("ghost", self.GHOST)
        ghost.surfaces[2].interaction_model.coating = SimpleCoating(0.0, 0.3)

        optic.updater.set_material(IdealMaterial(1.9), 1)
        optic.surfaces[2].interaction_model.bsdf = LambertianBSDF()

        step_coatings = [view.interaction_model.coating for view in ghost.surfaces]
        assert isinstance(step_coatings[2], SimpleCoating)
        assert isinstance(step_coatings[4], FresnelCoating)
        assert step_coatings[4] is ghost.surfaces[4].interaction_model.coating
        assert ghost.surfaces[2].interaction_model.bsdf is not None

    def test_interaction_model_set_on_one_step_stays(self, set_test_backend):
        optic = _build_optic()
        ghost = optic.add_sequence("ghost", self.GHOST)
        view = ghost.surfaces[2]
        own = copy.copy(view.interaction_model)
        own.coating = SimpleCoating(0.0, 0.3)
        view.interaction_model = own

        optic.surfaces[2].interaction_model.coating = SimpleCoating(0.5, 0.5)
        assert view.interaction_model is own
        assert_allclose(self._power(ghost), 0.3 * 0.5)  # 0.5 on the way out


class TestSequencedOpticSerialization:
    def test_serialization_round_trip_preserves_sequences(self):
        optic = _build_optic()
        optic.add_sequence("ghost", steps=[0, 1, (2, "reflect"), (1, "reflect"), 2, 3])

        data = optic.to_dict()
        assert "sequences" in data
        assert "ghost" in data["sequences"]

        restored = Optic.from_dict(data)
        assert "ghost" in restored.sequences
        assert len(restored.sequences["ghost"].surfaces) == 6
