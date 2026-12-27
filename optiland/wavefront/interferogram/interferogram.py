"""The Interferogram class: a measured height map and what follows from it."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
import numpy as np

import optiland.backend as be
from optiland.geometries.sag_error import SagErrorGeometry
from optiland.wavefront.interferogram.unwrapping import unwrap_phase
from optiland.wavefront.interferogram.zygo import read_zygo_dat
from optiland.zernike import ZernikeFit

if TYPE_CHECKING:
    from os import PathLike

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import ArrayLike, NDArray

    from optiland._types import ZernikeType
    from optiland.geometries.base import BaseGeometry

HeightUnit = Literal["waves", "nm", "mm"]


class Interferogram:
    """A measured height map of a surface, or of a wavefront.

    The Zernike polynomials use the smallest circle around the center of the map
    that contains all valid pixels, where the center is that of the box around
    the valid pixels. For a part with a circular edge, this is its aperture.

    Args:
        height: The height in mm, of shape (rows, columns), with NaN at invalid
            pixels. x increases with the column and y with the row index.
        pixel_size: The size of a pixel in mm. None if it is not known.
        wavelength: The wavelength in um, for results in waves. Defaults to
            0.6328.

    Attributes:
        height (NDArray): The height map in mm.
        pixel_size (float | None): The size of a pixel in mm.
        wavelength (float): The wavelength in um.
    """

    def __init__(
        self,
        height: ArrayLike,
        pixel_size: float | None = None,
        wavelength: float = 0.6328,
    ) -> None:
        self.height: NDArray[np.float64] = np.array(height, dtype=float)
        if self.height.ndim != 2:
            raise ValueError("height must be a two-dimensional map.")
        if not np.any(np.isfinite(self.height)):
            raise ValueError("The map has no valid pixel.")
        self.pixel_size = pixel_size
        self.wavelength = wavelength

    @classmethod
    def from_zygo_dat(cls, path: str | PathLike[str]) -> Interferogram:
        """Read the phase map of a binary MetroPro file.

        Args:
            path: The ``.dat`` file.

        Returns:
            The interferogram.
        """
        data = read_zygo_dat(path)
        return cls(data.height, data.pixel_size, data.wavelength)

    @classmethod
    def from_phase(
        cls,
        phase: ArrayLike,
        pixel_size: float | None = None,
        wavelength: float = 0.6328,
        waves_per_fringe: float = 0.5,
    ) -> Interferogram:
        """Unwrap a phase map and convert it to height.

        Args:
            phase: The wrapped or unwrapped phase in radians, NaN at invalid
                pixels.
            pixel_size: The size of a pixel in mm. None if it is not known.
            wavelength: The wavelength in um. Defaults to 0.6328.
            waves_per_fringe: The height for a phase change of 2 pi, in
                wavelengths. Defaults to 0.5, for a surface tested in
                reflection. Use 1 for a transmitted wavefront in single pass.

        Returns:
            The interferogram.
        """
        scale = wavelength * 1e-3 * waves_per_fringe / (2 * np.pi)
        return cls(unwrap_phase(phase) * scale, pixel_size, wavelength)

    @cached_property
    def _circle(self) -> tuple[float, float, float]:
        """The center (column, row) and radius of the map in pixels."""
        rows, columns = np.nonzero(np.isfinite(self.height))
        x0 = (columns.min() + columns.max()) / 2
        y0 = (rows.min() + rows.max()) / 2
        radius = np.hypot(columns - x0, rows - y0).max()
        return float(x0), float(y0), float(radius)

    def _points(self) -> tuple[NDArray, NDArray, NDArray]:
        """The normalized x, y and the height in mm of the valid pixels."""
        x0, y0, radius = self._circle
        if radius == 0:
            raise ValueError("A map with one valid pixel has no aperture.")
        rows, columns = np.nonzero(np.isfinite(self.height))
        x, y = (columns - x0) / radius, (rows - y0) / radius
        return x, y, self.height[rows, columns]

    @property
    def radius(self) -> float | None:
        """The radius of the Zernike circle in mm, None without a pixel size."""
        return None if self.pixel_size is None else self._circle[2] * self.pixel_size

    def _factor(self, unit: HeightUnit) -> float:
        """The factor from mm to a unit."""
        factors = {"waves": 1e3 / self.wavelength, "nm": 1e6, "mm": 1.0}
        if unit not in factors:
            raise ValueError(f"unit must be one of {list(factors)}, got {unit!r}.")
        return factors[unit]

    def pv(self, unit: HeightUnit = "waves") -> float:
        """The difference of the highest and the lowest point.

        Args:
            unit: "waves", "nm" or "mm". Defaults to "waves".

        Returns:
            The peak-to-valley height.
        """
        span = np.nanmax(self.height) - np.nanmin(self.height)
        return float(span * self._factor(unit))

    def rms(self, unit: HeightUnit = "waves") -> float:
        """The root mean square height about the mean.

        Tilt and power count as error. Remove them first with :meth:`remove`.

        Args:
            unit: "waves", "nm" or "mm". Defaults to "waves".

        Returns:
            The RMS height.
        """
        return float(np.nanstd(self.height) * self._factor(unit))

    def zernike_fit(
        self,
        zernike_type: ZernikeType = "fringe",
        num_terms: int = 37,
        unit: HeightUnit = "waves",
    ) -> ZernikeFit:
        """Fit Zernike polynomials to the map.

        Args:
            zernike_type: "fringe", "standard" or "noll". Defaults to "fringe".
            num_terms: The number of terms. Defaults to 37.
            unit: The unit of the coefficients: "waves", "nm" or "mm".
                Defaults to "waves".

        Returns:
            The fit. Its ``coeffs`` are the coefficients.
        """
        x, y, z = self._points()
        z = z * self._factor(unit)
        return ZernikeFit(
            be.array(x), be.array(y), be.array(z), zernike_type, num_terms
        )

    def remove(self, num_terms: int = 4) -> Interferogram:
        """Subtract the first Fringe Zernike terms of the fit.

        The terms are fitted together, and only to these terms.

        Args:
            num_terms: The number of terms: 1 for piston, 3 also for tilt, and
                4 (default) also for power, which depends on how the part was
                placed in the interferometer.

        Returns:
            A new interferogram with the rest.
        """
        fit = self.zernike_fit("fringe", num_terms, unit="mm")
        height = self.height.copy()
        height[np.isfinite(height)] -= be.to_numpy(
            fit.zernike.poly(fit.radius, fit.phi)
        )
        return Interferogram(height, self.pixel_size, self.wavelength)

    def sag_error(
        self,
        base: BaseGeometry,
        seen_from: Literal["-z", "+z"],
        num_terms: int = 37,
        norm_radius: float | None = None,
    ) -> SagErrorGeometry:
        """Add the measured form error to the nominal geometry of a surface.

        The result is the surface as it was made. Assign it to the ``geometry``
        of the surface to trace it.

        The height is positive where the surface is higher toward the
        interferometer. An interferometer on the -z side sees a high point as a
        smaller sag, and sees the x axis mirrored. This method accounts for both.
        It assumes that the y axis of the map is that of the surface.

        Args:
            base: The nominal geometry.
            seen_from: The side of the surface that the interferometer was on.
            num_terms: The number of Fringe Zernike terms. Defaults to 37.
            norm_radius: The radius in mm that the map covers on the surface.
                Defaults to the radius from the pixel size.

        Returns:
            The geometry with the form error.

        Raises:
            ValueError: If the side is unknown, or if neither a radius nor a
                pixel size is given.
        """
        if seen_from not in ("-z", "+z"):
            raise ValueError(f"seen_from must be '-z' or '+z', got {seen_from!r}.")
        if norm_radius is None:
            norm_radius = self.radius
        if norm_radius is None:
            raise ValueError("The map has no pixel size: give norm_radius.")
        height = self.height if seen_from == "+z" else -self.height[:, ::-1]
        fit = Interferogram(height).zernike_fit("fringe", num_terms, unit="mm")
        return SagErrorGeometry(base, fit.coeffs, norm_radius)

    def view(
        self,
        unit: HeightUnit = "waves",
        figsize: tuple[float, float] = (7, 5.5),
        *,
        show: bool = True,
    ) -> tuple[Figure, Axes]:
        """Plot the height map.

        Args:
            unit: The unit of the height: "waves", "nm" or "mm".
            figsize: The size of the figure in inches.
            show: Whether to call ``plt.show()``. Defaults to True.

        Returns:
            The figure and its axes.
        """
        rows, columns = self.height.shape
        scale, label = (1.0, "pixels")
        if self.pixel_size is not None:
            scale, label = self.pixel_size, "mm"
        fig, ax = plt.subplots(figsize=figsize)
        image = ax.imshow(
            self.height * self._factor(unit),
            origin="lower",
            extent=(0, columns * scale, 0, rows * scale),
        )
        fig.colorbar(image, ax=ax, label=f"Height ({unit})")
        ax.set_xlabel(f"x ({label})")
        ax.set_ylabel(f"y ({label})")
        ax.set_title(f"PV {self.pv(unit):.4g}, RMS {self.rms(unit):.4g} {unit}")
        if show:
            plt.show()
        return fig, ax
