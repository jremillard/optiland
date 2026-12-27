"""Analysis Base Module

This module contains the abstract base class for all analysis
classes in the Optiland package.

Kramer Harrison, 2025
"""

from __future__ import annotations

import abc
import importlib.metadata
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.fields import AngleField
from optiland.utils import resolve_wavelengths

if TYPE_CHECKING:
    from optiland.optic import Optic


def _optiland_version() -> str:
    try:
        return importlib.metadata.version("optiland")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _to_list(values: Any) -> Any:
    """Convert an array or tensor to nested lists that are valid JSON.

    Args:
        values: A scalar, array or tensor of either backend.

    Returns:
        A float or nested list of floats, with NaN and infinity as None.
    """
    array = np.asarray(be.to_numpy(values), dtype=float)
    return np.where(np.isfinite(array), array.astype(object), None).tolist()


def field_unit(optic: Optic) -> str:
    """Return the unit of the field values of an optic.

    Args:
        optic: The optic whose fields are given.

    Returns:
        ``"deg"`` for fields given as angles, else ``"mm"``.
    """
    definition = optic.fields.require_definition()
    return "deg" if isinstance(definition, AngleField) else "mm"


class ResultsDictMixin:
    """Gives an analysis its results as numbers that can be written as JSON.

    A class supports ``to_dict`` once it overrides ``_results_dict``. It reads
    ``fields`` and ``wavelengths``, unless the class overrides
    ``_results_fields`` or ``_results_wavelengths``.
    """

    def to_dict(self) -> dict[str, Any]:
        """Return the analysis results as a JSON-serializable dictionary.

        Returns:
            A dictionary with the keys ``analysis`` (class name),
            ``optiland_version``, ``fields`` (normalized ``[Hx, Hy]`` pairs,
            empty if the analysis takes no fields), ``wavelengths`` (um),
            ``units`` and ``results``. The layout of ``results`` is documented
            on each class's ``_results_dict``. NaN and infinite values are
            given as None.

        Raises:
            NotImplementedError: If the analysis does not support ``to_dict``.
        """
        results = self._results_dict()
        return {
            "analysis": type(self).__name__,
            "optiland_version": _optiland_version(),
            "fields": self._results_fields(),
            "wavelengths": self._results_wavelengths(),
            "units": {"fields": "normalized", "wavelengths": "um"}
            | self._results_units(),
            "results": results,
        }

    def _results_dict(self) -> dict[str, Any]:
        """Return the analysis-specific part of ``to_dict``.

        Subclasses override this to support ``to_dict``. The returned values
        must be JSON-serializable.

        Raises:
            NotImplementedError: Always, unless overridden.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support to_dict() yet. "
            "Read its `data` attribute instead."
        )

    def _results_units(self) -> dict[str, str]:
        """Return the units of the quantities in ``_results_dict``."""
        return {}

    def _results_fields(self) -> list[list[float]]:
        """Return the normalized fields of the results, empty if there are none."""
        return [
            _to_list(getattr(field, "coord", field))
            for field in getattr(self, "fields", [])
        ]

    def _results_wavelengths(self) -> list[float]:
        """Return the wavelengths of the results in um."""
        return [float(wp.value) for wp in self.wavelengths]


class BaseAnalysis(ResultsDictMixin, abc.ABC):
    """Base class for all analysis routines.

    Args:
        optic (Optic): The optic object to analyze.
        wavelengths (str or list, optional): The wavelengths to analyze.
            Can be 'all', 'primary', or a list of wavelength values.
            Defaults to 'all'.

    Attributes:
        optic (Optic): The optic object being analyzed.
        wavelengths (list): The list of wavelengths (in µm) being analyzed.
        data: The generated analysis data. This is populated by the
              `_generate_data` method implemented by subclasses.
    """

    def __init__(self, optic: Optic, wavelengths: str | list = "all"):
        self.optic = optic
        self.wavelengths = resolve_wavelengths(optic, wavelengths)
        self.data = self._generate_data()

    @abc.abstractmethod
    def _generate_data(self):
        """Abstract method to generate analysis-specific data.

        This method must be implemented by subclasses. It should perform
        the necessary calculations and return the data to be stored in
        `self.data`.
        """
        pass

    @abc.abstractmethod
    def view(self, figsize=None, *, show: bool = True, **kwargs):
        """Visualize the analysis data.

        Args:
            figsize (tuple, optional): Figure size passed to matplotlib.
            show (bool): If True (default), calls plt.show(). Set to False
                for headless use (e.g. saving to file, CI environments).
            **kwargs: Additional keyword arguments for customization.

        Returns:
            The matplotlib Figure object (or a tuple starting with the Figure).
        """
        pass
