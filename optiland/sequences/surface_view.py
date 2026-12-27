"""SurfaceView: a per-sequence proxy over a shared base ``Surface``.

A ``SurfaceView`` shares geometry, material, aperture and coating with a
base :class:`~optiland.surfaces.standard_surface.Surface` by reference, but
owns its own per-visit record buffers, direction and interaction model. It
implements the same duck-typed interface that ``_TracingCoordinator`` and
the ``BaseRays`` subclasses use (``reset``, ``geometry``, ``_trace_real``,
``_record_real``, ``_trace_paraxial``, ``_record_paraxial``), so it traces
through the existing, unforked tracing pipeline with zero changes to
``Surface`` or the rays classes.

Kramer Harrison, 2026
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from optiland.coatings import BaseCoating
    from optiland.interactions.base import BaseInteractionModel
    from optiland.materials import BaseMaterial
    from optiland.physical_apertures import BaseAperture
    from optiland.rays import ParaxialRays, RealRays
    from optiland.surfaces.standard_surface import Surface


def resolve_view_materials(
    base_surface: Surface,
    reverse: bool,
    interaction_override: str | None,
) -> tuple[BaseMaterial, BaseMaterial]:
    """Resolve a view's incident/exit materials from its base surface.

    Args:
        base_surface: The shared base surface.
        reverse: Whether this step traverses the surface in the reverse
            physical direction.
        interaction_override: ``"reflect"``, ``"refract"``, or ``None``.

    Returns:
        The ``(material_pre, material_post)`` pair for this view.
    """
    if reverse:
        material_pre = base_surface.material_post
        material_post = base_surface.material_pre
    else:
        material_pre = base_surface.material_pre
        material_post = base_surface.material_post

    if interaction_override == "reflect":
        # A reflection never crosses into the far medium: the ray leaves on
        # the same side it arrived on.
        material_post = material_pre

    return material_pre, material_post


class SurfaceView:
    """A view of a base ``Surface`` within one step of a sequence.

    Geometry, aperture, and coating/BSDF objects are shared with the base
    surface by reference, so editing the base surface (or optimizing a
    variable on it) is immediately visible through every view. Record
    buffers, the interaction model instance, and the traversal direction
    are owned by the view. The interaction model follows the base surface: what
    is assigned on the base model later, or a new material next to a polarized
    coating, reaches the view at its next use.

    Args:
        base_surface: The shared base surface.
        reverse: Whether this step traverses the surface in the reverse
            physical direction.
        interaction_override: ``"reflect"``, ``"refract"``, or ``None`` to
            use the base surface's nominal interaction.
        previous_view: The preceding view in the sequence, or ``None`` if
            this is the first step.
    """

    def __init__(
        self,
        base_surface: Surface,
        reverse: bool = False,
        interaction_override: str | None = None,
        previous_view: SurfaceView | None = None,
    ):
        self.base_surface = base_surface
        self.reverse = reverse
        self.interaction_override = interaction_override
        self.previous_view = previous_view

        self._base_model: BaseInteractionModel | None = None
        self._inherited: dict[str, Any] = {}
        self._coating_inputs: tuple[Any, ...] = ()
        self._view_coating: BaseCoating | None = None
        self.reset()

    @property
    def interaction_model(self) -> BaseInteractionModel:
        """The view's own interaction model, up to date with the base surface.

        An attribute that was assigned on this model itself is kept.
        """
        base_model = self.base_surface.interaction_model
        if base_model is not self._base_model:
            self._base_model = base_model
            self._interaction_model = copy.copy(base_model)
            self._inherited = dict(vars(base_model))

        own = vars(self._interaction_model)
        wanted = self._wanted_attributes(base_model)
        for name, value in wanted.items():
            is_inherited = own.get(name) is self._inherited.get(name)
            if is_inherited and own.get(name) is not value:
                own[name] = value
        self._inherited = wanted
        return self._interaction_model

    @interaction_model.setter
    def interaction_model(self, model: BaseInteractionModel) -> None:
        self._base_model = self.base_surface.interaction_model
        self._inherited = self._wanted_attributes(self._base_model)
        self._interaction_model = model

    def _wanted_attributes(self, base_model: BaseInteractionModel) -> dict[str, Any]:
        """Return the attributes of the base model as this view needs them.

        Args:
            base_model: The interaction model of the base surface.

        Returns:
            The attribute values by name.
        """
        wanted = dict(vars(base_model))
        wanted["parent_surface"] = self
        if self.interaction_override is not None:
            wanted["is_reflective"] = self.interaction_override == "reflect"
        wanted["coating"] = self._bind_coating(wanted.get("coating"))
        return wanted

    def _bind_coating(self, coating: BaseCoating | None) -> BaseCoating | None:
        """Bind a polarized coating to this view's resolved media.

        The bound coating is kept until the base coating, its layers or the media
        change. The layer objects themselves are those of the base coating.

        Args:
            coating: The coating of the base surface.

        Returns:
            The bound coating, or ``coating`` itself if it does not depend on the
            media.
        """
        from optiland.coatings import FresnelCoating, ThinFilmCoating

        if isinstance(coating, FresnelCoating):
            layers = []
            substrate = self._coating_substrate(coating.material_post)
        elif isinstance(coating, ThinFilmCoating):
            layers = list(coating.stack.layers)
            substrate = self._coating_substrate(coating.stack.substrate_material)
        else:
            return coating

        # A mirror is always met on its coated side, in either direction.
        if self.reverse and not self._is_mirror_reflection:
            layers.reverse()

        inputs = (coating, self.material_pre, substrate, *layers)
        if [id(item) for item in inputs] != [id(item) for item in self._coating_inputs]:
            self._coating_inputs = inputs
            if isinstance(coating, FresnelCoating):
                self._view_coating = FresnelCoating(self.material_pre, substrate)
            else:
                self._view_coating = ThinFilmCoating(self.material_pre, substrate)
                self._view_coating.stack.layers.extend(layers)
        return self._view_coating

    @property
    def _is_mirror_reflection(self) -> bool:
        """Whether this step reflects at a surface that is itself a mirror."""
        return (
            self.interaction_override != "refract"
            and self.base_surface.interaction_model.is_reflective
        )

    def _coating_substrate(self, own_substrate: BaseMaterial) -> BaseMaterial:
        """Return the medium behind the coating, seen from the incident side.

        A reflected ray stays in the incident medium, so ``material_post`` of a
        reflecting view is not the medium behind the coating. For a mirror that
        medium is known to the coating only; for a refracting surface used in
        reflection (a ghost bounce) it is the medium on the far side.

        Args:
            own_substrate: The substrate of the base surface's coating.

        Returns:
            The substrate of this view's coating.
        """
        if self._is_mirror_reflection:
            return own_substrate
        _, far_medium = resolve_view_materials(self.base_surface, self.reverse, None)
        return far_medium

    # -- Shared-by-reference passthrough properties -----------------------

    @property
    def geometry(self):
        return self.base_surface.geometry

    @property
    def aperture(self) -> BaseAperture | None:
        return self.base_surface.aperture

    @property
    def semi_aperture(self) -> float | None:
        return self.base_surface.semi_aperture

    @property
    def is_stop(self) -> bool:
        return self.base_surface.is_stop

    @property
    def comment(self) -> str:
        return self.base_surface.comment

    @property
    def surface_type(self) -> str | None:
        return self.base_surface.surface_type

    @property
    def thickness(self) -> float:
        return self.base_surface.thickness

    # -- Owned, per-view material resolution -------------------------------

    @property
    def material_pre(self) -> BaseMaterial:
        pre, _ = resolve_view_materials(
            self.base_surface, self.reverse, self.interaction_override
        )
        return pre

    @property
    def material_post(self) -> BaseMaterial:
        _, post = resolve_view_materials(
            self.base_surface, self.reverse, self.interaction_override
        )
        return post

    @property
    def previous_surface(self):
        """Anchor for ``BaseInteractionModel.material_pre``'s chain lookup.

        ``BaseInteractionModel.material_pre`` resolves as
        ``self.parent_surface.previous_surface.material_post``. Views resolve
        their materials directly from the base surface (see
        :func:`resolve_view_materials`) rather than by walking a physical
        chain, so this returns a stand-in object exposing exactly that
        already-resolved value — always taking the non-``None`` branch,
        which keeps the first-step case correct too.
        """
        return SimpleNamespace(material_post=self.material_pre)

    # -- Tracing pipeline ----------------------------------------------------
    #
    # Every kernel below dispatches to the *base surface's class*, bound to
    # ``self`` (the view). This is deliberate, not cosmetic: some Surface
    # subclasses override these kernels — ObjectSurface.trace() skips
    # localize/globalize entirely (the object is often at z=-inf, where that
    # transform is undefined), and ImageSurface/ObjectSurface override the
    # paraxial and/or real-ray kernels to no-ops. Reimplementing the generic
    # Surface physics inline here would silently diverge from those
    # overrides for object/image steps. Dispatching through
    # ``type(self.base_surface)`` reuses whatever kernel actually applies,
    # bound to the view so it reads/writes the view's own state (geometry,
    # material_pre/post, aperture, interaction_model, and record buffers all
    # resolve through the view's own attributes) — the same "ride the
    # existing coordinator" approach the base tracing pipeline itself uses.

    def reset(self) -> None:
        """Resets the recorded information owned by this view."""
        type(self.base_surface).reset(self)

    def trace(self, rays):
        return type(self.base_surface).trace(self, rays)

    @property
    def _coordinator(self):
        from optiland.surfaces.standard_surface import _TracingCoordinator

        try:
            return self.__coordinator
        except AttributeError:
            self.__coordinator = _TracingCoordinator()
            return self.__coordinator

    def _trace_paraxial(self, rays: ParaxialRays) -> ParaxialRays:
        return type(self.base_surface)._trace_paraxial(self, rays)

    def _trace_real(self, rays: RealRays) -> RealRays:
        return type(self.base_surface)._trace_real(self, rays)

    def _record_paraxial(self, rays: ParaxialRays) -> None:
        type(self.base_surface)._record_paraxial(self, rays)

    def _record_real(self, rays: RealRays) -> None:
        type(self.base_surface)._record_real(self, rays)

    def __repr__(self) -> str:
        direction = "reverse" if self.reverse else "forward"
        override = self.interaction_override or "nominal"
        return (
            f"SurfaceView(base={self.base_surface!r}, {direction}, "
            f"interaction={override})"
        )
