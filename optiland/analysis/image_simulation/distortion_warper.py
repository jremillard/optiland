"""Distortion warping for image simulation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be

from ..distortion_strategies import ChiefRayReferencePoint

if TYPE_CHECKING:
    from optiland._types import BEArray

    from ..distortion_strategies import ReferencePointStrategy


class DistortionWarper:
    """
    Handles geometric distortion and lateral color by creating a warp map
    that transforms the ideal image coordinates to the distorted image plane.

    Args:
        optic (Optic): The optical system.
        source_fov (tuple): (max_x, max_y) of the source field in system units
                            (degrees for infinite, mm for finite).
                            If None, attempts to infer from optic.fields.max_field.
        reference_point (ReferencePointStrategy, optional): Strategy used to
            locate per-field image reference points. Defaults to
            :class:`ChiefRayReferencePoint` (chief-ray intercept). Supply a
            :class:`CentroidReferencePoint` to warp off-axis, freeform, or
            obscured systems where no chief ray can be traced.
    """

    def __init__(
        self,
        optic,
        source_fov=None,
        reference_point: ReferencePointStrategy | None = None,
    ):
        self.optic = optic
        self.reference_point = reference_point or ChiefRayReferencePoint()

        if source_fov is None:
            # Infer from optic
            # Assuming rotationally symmetric max field if single value
            max_f = self.optic.fields.max_field
            self.source_fov = (max_f, max_f)
        else:
            self.source_fov = source_fov

    def _poly_features(self, x, y, degree):
        """Generates polynomial features [1, x, y, x^2, xy, y^2, ...]"""
        features = []
        for d in range(degree + 1):
            for i in range(d + 1):
                j = d - i
                features.append((x**i) * (y**j))
        return be.stack(features, axis=1)

    def _source_grid(self, num_grid_points):
        """Square grid of points over the source field.

        Args:
            num_grid_points (int): Number of points along each axis.

        Returns:
            tuple: The flattened source coordinates x and y in [-1, 1], and the
            normalized field coordinates Hx and Hy of the same points.
        """
        max_fx, max_fy = self.source_fov
        linear = be.linspace(-1.0, 1.0, num_grid_points)
        gx, gy = be.meshgrid(linear, linear)
        gx_flat = gx.flatten()
        gy_flat = gy.flatten()

        # Normalize the physical field relative to Optic's full field for tracing
        optic_max = self.optic.fields.max_field
        hx_norm = gx_flat * max_fx / optic_max
        hy_norm = gy_flat * max_fy / optic_max
        return gx_flat, gy_flat, hx_norm, hy_norm

    def image_pixel_pitch(
        self, wavelength: float, image_shape: tuple[int, int], num_grid_points: int = 25
    ) -> tuple[BEArray, BEArray]:
        """Mean size of a source image pixel, projected onto the image surface.

        The source image covers the whole source field, so this is the extent of
        the image of that field divided by the number of pixels.

        Args:
            wavelength (float): The wavelength in micrometers.
            image_shape (tuple[int, int]): The (H, W) shape of the source image.
            num_grid_points (int): Number of field points along each axis from
                which the extent is found. Defaults to 25.

        Returns:
            tuple[BEArray, BEArray]: The pitch along x (columns) and y (rows), in mm.
        """
        _, _, hx, hy = self._source_grid(num_grid_points)
        x, y = self.reference_point.locate(self.optic, hx, hy, wavelength)
        H, W = image_shape
        return (be.max(x) - be.min(x)) / W, (be.max(y) - be.min(y)) / H

    def reversed_image_axes(
        self, wavelength: float, num_grid_points: int = 25
    ) -> tuple[bool, bool]:
        """Whether the image coordinates fall while the field coordinates rise.

        This is so along both axes for the inverted image of a finite object. A
        fold can reverse a single axis.

        Args:
            wavelength (float): The wavelength in micrometers.
            num_grid_points (int): Number of field points along each axis from
                which the direction is found. Defaults to 25.

        Returns:
            tuple[bool, bool]: The flags of the x axis and of the y axis.
        """
        gx, gy, hx, hy = self._source_grid(num_grid_points)
        x, y = self.reference_point.locate(self.optic, hx, hy, wavelength)
        # The field grid is symmetric, so these are the signs of the mean slopes.
        return bool(be.sum(x * gx) < 0), bool(be.sum(y * gy) < 0)

    def generate_distortion_map(
        self, wavelength, image_shape, num_grid_points=25, degree=5
    ):
        """
        Generates the sampling grid required by grid_sample to warp the source image
        using a polynomial fit to the distortion.

        The target pixel grid is the detector, so it is the same for every
        wavelength: it is centered on and spans the image of the source field at
        the primary wavelength of the optic. The images of the other wavelengths
        therefore keep their lateral color. Points of the target grid that no
        source point reaches map to coordinates outside [-1, 1].
        """
        H, W = image_shape

        # 1. Trace Grid (normalized coordinates)
        gx_flat, gy_flat, hx_norm, hy_norm = self._source_grid(num_grid_points)

        # 2. Get Landing Coordinates (Real Image Plane) via the reference-point
        # strategy, so obscured/off-axis systems can be warped via the bundle
        # centroid when no chief ray exists.
        x_real, y_real = self.reference_point.locate(
            self.optic, hx_norm, hy_norm, wavelength
        )

        # The detector grid is set by the primary wavelength alone. A grid fitted
        # to each wavelength would cancel the lateral color.
        primary = self.optic.primary_wavelength
        if float(wavelength) == float(primary):
            x_ref, y_ref = x_real, y_real
        else:
            x_ref, y_ref = self.reference_point.locate(
                self.optic, hx_norm, hy_norm, primary
            )

        # Center relative to the field-center reference point
        cx, cy = self.reference_point.locate(self.optic, 0.0, 0.0, primary)
        x_real, y_real = x_real - cx[0], y_real - cy[0]
        x_ref, y_ref = x_ref - cx[0], y_ref - cy[0]

        # Normalize physical coordinates to [-1, 1] for a stable polynomial fit
        max_x = be.max(be.abs(x_real))
        max_y = be.max(be.abs(y_real))
        scale_x = max_x if float(max_x) > 0 else 1.0
        scale_y = max_y if float(max_y) > 0 else 1.0

        x_norm = x_real / scale_x
        y_norm = y_real / scale_y

        # 3. Fit Polynomial: (x_norm, y_norm) -> (gx, gy)
        X_features = self._poly_features(x_norm, y_norm, degree)

        # Solve X * c = gx  => c = lstsq(X, gx)
        c_gx = be.lstsq(X_features, gx_flat)
        c_gy = be.lstsq(X_features, gy_flat)

        # Check fit error to warn about discretization noise or poor fit
        pred_gx = be.matmul(X_features, c_gx)
        pred_gy = be.matmul(X_features, c_gy)
        err_gx = be.max(be.abs(pred_gx - gx_flat))
        err_gy = be.max(be.abs(pred_gy - gy_flat))

        max_err = float(be.max(be.array([err_gx, err_gy])))
        if max_err > 0.05:
            import warnings

            warnings.warn(
                f"Distortion mapping polynomial fit error is high (max error: "
                f"{max_err:.3f} in normalized field units). If using "
                "CentroidReferencePoint, consider increasing `num_rays` to "
                "reduce discretization noise.",
                UserWarning,
                stacklevel=2,
            )

        # 4. Evaluate on Target Grid (Detector Pixels)
        min_x_grid, max_x_grid = be.min(x_ref), be.max(x_ref)
        min_y_grid, max_y_grid = be.min(y_ref), be.max(y_ref)

        # Create target mesh (H, W)
        ty = be.linspace(max_y_grid, min_y_grid, H)
        tx = be.linspace(min_x_grid, max_x_grid, W)
        grid_x, grid_y = be.meshgrid(tx, ty)

        # Normalize target grid by the same scale factors
        grid_x_norm = grid_x.flatten() / scale_x
        grid_y_norm = grid_y.flatten() / scale_y

        X_grid = self._poly_features(grid_x_norm, grid_y_norm, degree)

        # Predict normalized coordinates for every pixel
        target_gx = be.matmul(X_grid, c_gx).reshape([H, W])
        target_gy = be.matmul(X_grid, c_gy).reshape([H, W])

        # Stack (H, W, 2) and add batch dim (1, H, W, 2)
        grid = be.stack((target_gx, -target_gy), axis=-1)
        return (
            grid.unsqueeze(0)
            if hasattr(grid, "unsqueeze")
            else be.array(grid[None, ...])
        )

    def warp_image(self, image, distortion_grid):
        """
        Warps the input image using the provided distortion grid.
        """
        image = be.array(image)
        distortion_grid = be.array(distortion_grid)

        # grid_sample expects (N, C, H, W) input
        ndim = image.ndim

        if ndim == 2:
            # (H, W) -> (1, 1, H, W)
            img_input = image[None, None, :, :]
        elif ndim == 3:
            # (B, H, W) -> (B, 1, H, W)
            img_input = image[:, None, :, :]
        elif ndim == 4:
            # (B, C, H, W)
            img_input = image
        else:
            raise ValueError(
                "image must have shape (H, W), (B, H, W), or (B, C, H, W)."
            )

        N = img_input.shape[0]
        if distortion_grid.shape[0] != N:
            # Tile the grid to match batch size
            distortion_grid = be.tile(distortion_grid, (N, 1, 1, 1))

        output = be.grid_sample(
            img_input,
            distortion_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

        # Restore shape
        if ndim == 2:
            return output[0, 0]
        if ndim == 3:
            return output[:, 0, :, :]
        return output
