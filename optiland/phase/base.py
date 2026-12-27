"""
Provides the abstract base class for all phase profile strategies.
"""

from __future__ import annotations

import abc
import typing
import warnings

from optiland import backend as be

if typing.TYPE_CHECKING:
    from optiland.surfaces.standard_surface import Surface


class BasePhaseProfile(abc.ABC):
    """Abstract base class for defining phase profiles on a surface.

    This class defines the interface that all phase profile strategies must
    implement. It uses a registry pattern to handle serialization and
    deserialization, allowing for easy extension with custom phase profiles.
    """

    _registry = {}

    def __init__(self):
        self.parent_surface: Surface | None = None

    def __init_subclass__(cls, **kwargs):
        """Registers subclasses for deserialization."""
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "phase_type"):
            cls._registry[cls.phase_type] = cls

    @property
    def efficiency(self) -> float:
        """The diffraction efficiency of the phase profile.

        Returns:
            The efficiency, a value between 0 and 1.
        """
        return 1.0

    def scale(self, scale_factor: float) -> BasePhaseProfile:
        """Returns the profile of a system that is ``scale_factor`` times larger.

        All ray directions must stay the same, so the new phase is
        ``s * phi(x / s, y / s)`` for the factor ``s``. This profile itself is not
        changed, because other surfaces may use it too.

        The default warns and returns the unscaled profile. Override it in a
        profile whose phase depends on the position.

        Args:
            scale_factor: The factor by which the optical system is scaled.

        Returns:
            The profile to use in the scaled system.
        """
        warnings.warn(
            f"{type(self).__name__} does not define scale(), so its phase is not "
            "scaled with the optical system.",
            stacklevel=2,
        )
        return self

    @abc.abstractmethod
    def get_phase(self, x: be.Array, y: be.Array, wavelength: be.Array) -> be.Array:
        """Calculates the phase added by the profile at coordinates (x, y).

        Args:
            x: The x-coordinates of the points of interest.
            y: The y-coordinates of the points of interest.

        Returns:
            The phase at each (x, y) coordinate.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def get_gradient(
        self, x: be.Array, y: be.Array, wavelength: be.Array
    ) -> tuple[be.Array, be.Array, be.Array]:
        """Calculates the gradient of the phase at coordinates (x, y).

        Args:
            x: The x-coordinates of the points of interest.
            y: The y-coordinates of the points of interest.

        Returns:
            A tuple containing the x, y, and z components of the phase gradient
            (d_phi/dx, d_phi/dy, d_phi/dz).
        """
        raise NotImplementedError

    @abc.abstractmethod
    def get_paraxial_gradient(self, y: be.Array, wavelength: be.Array) -> be.Array:
        """Calculates the paraxial phase gradient at y-coordinate.

        This is the gradient d_phi/dy evaluated at x=0.

        Args:
            y: The y-coordinates of the points of interest.

        Returns:
            The paraxial phase gradient at each y-coordinate.
        """
        raise NotImplementedError

    def flip(self) -> None:  # noqa: B027
        """Turns the profile around, as when the surface order is reversed.

        The phase itself must not change: light picks up the same phase from both
        sides. A profile that stores the phase therefore has nothing to do, which
        is the default. Override this method in a profile that computes the phase
        from the materials of its surface, which a flip exchanges.
        """

    def expand(self, factor: float) -> BasePhaseProfile:
        """Returns the profile after its substrate grew by a factor.

        The pattern lies on the substrate and moves with it, so the new phase is
        ``phi(x / factor, y / factor)``. This profile itself is not changed,
        because other surfaces may use it too.

        The default warns and returns the same profile. Override it in a profile
        whose phase depends on the position.

        Args:
            factor: The linear expansion factor, ``1 + alpha * dT``.

        Returns:
            The profile of the expanded surface.
        """
        warnings.warn(
            f"{type(self).__name__} does not define expand(), so its phase keeps "
            "its size when the surface expands.",
            stacklevel=2,
        )
        return self

    def get_paraxial_curvature(self, wavelength: be.Array) -> be.Array:
        """Calculates the second derivative d2_phi/dy2 at the vertex (x=y=0).

        This part of the phase has first-order power. A constant gradient (a
        linear grating) only deflects the axis.

        The default is a central difference of ``get_paraxial_gradient`` over
        2 µm. Override it for a closed form, or if the gradient is not smooth.

        Args:
            wavelength: The wavelength in µm.

        Returns:
            The phase curvature at the vertex, in rad/mm^2.
        """
        step = 1e-3
        points = be.array([-step, step])
        gradient = self.get_paraxial_gradient(points, wavelength)
        return (gradient[1] - gradient[0]) / (2 * step)

    def to_dict(self) -> dict:
        """Serializes the phase profile to a dictionary.

        Returns:
            A dictionary representation of the phase profile.
        """
        return {"phase_type": self.phase_type}

    @classmethod
    def from_dict(cls, data: dict) -> BasePhaseProfile:
        """Deserializes a phase profile from a dictionary.

        Args:
            data: A dictionary representation of a phase profile.

        Returns:
            An instance of a `BasePhaseProfile` subclass.

        Raises:
            ValueError: If the `phase_type` is unknown.
        """
        phase_type = data.get("phase_type")
        if phase_type not in cls._registry:
            raise ValueError(f"Unknown phase profile type: {phase_type}")

        # Delegate to the correct subclass's from_dict
        return cls._registry[phase_type].from_dict(data)
