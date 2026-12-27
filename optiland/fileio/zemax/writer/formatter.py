"""Optic to Zemax Converter

Converts an Optiland Optic object into a ZemaxDataModel. This is the mirror
of ZemaxToOpticConverter and is the first stage of the write pipeline.

Kramer Harrison, 2024
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any

from scipy.spatial.transform import Rotation

import optiland.backend as be
from optiland.apodization import GaussianApodization
from optiland.fileio._surface_common import vertex_spacings
from optiland.fileio.common import (
    WL_D,
    compute_abbe_number,
    field_type_string,
    is_air,
    reject_unsupported_ideal_absorption,
    validate_material_propagation,
    warn_apodization,
    warn_pickups_solves,
    warn_surface_coatings,
)
from optiland.fileio.zemax.model import ZemaxDataModel
from optiland.fileio.zemax.surfaces import (
    CoordinateBreakSurfaceHandler,
    get_handler_for_optiland_type,
)
from optiland.materials.agf import AGFMaterial
from optiland.materials.data import DataMaterial
from optiland.materials.material import Material
from optiland.materials.model_material import ModelMaterial

if TYPE_CHECKING:
    from optiland.coordinate_system import CoordinateSystem
    from optiland.optic import Optic

# Map from Optiland aperture type to Zemax operand string
_AP_TYPE_TO_OPERAND: dict[str, str] = {
    "EPD": "ENPD",
    "imageFNO": "FNUM",
    "paraxialImageFNO": "PFIL",
    "objectNA": "OBNA",
    "float_by_stop_size": "FLOA",
}

# Map from Optiland field type string to Zemax FTYP integer
_FIELD_TYPE_TO_FTYP: dict[str, int] = {
    "angle": 0,
    "object_height": 1,
    "paraxial_image_height": 2,
    "real_image_height": 3,
}

# Map from Optiland geometry str() to Optiland surface type string.
# "Planar" (flat surface) maps to "standard" since Zemax encodes it as
# TYPE STANDARD with CURV 0.
_GEOM_STR_TO_TYPE: dict[str, str] = {
    "Planar": "standard",
    "Standard": "standard",
    "Even Asphere": "even_asphere",
    "Odd Asphere": "odd_asphere",
    "Toroidal": "toroidal",
}


class OpticToZemaxConverter:
    """Converts an Optic object to a ZemaxDataModel.

    This is the mirror of ZemaxToOpticConverter and constitutes the first
    stage of the write pipeline (Optic -> ZemaxDataModel -> text lines).

    Args:
        optic: The Optic to convert.
    """

    def __init__(self, optic: Optic):
        self._optic = optic

    def convert(self) -> ZemaxDataModel:
        """Build and return the ZemaxDataModel for the optic.

        Returns:
            A populated ZemaxDataModel ready for ZemaxFileEncoder.
        """
        validate_material_propagation(self._optic)
        model = ZemaxDataModel()
        model.name = self._optic.name
        self._convert_aperture(model)
        self._convert_apodization(model)
        self._convert_fields(model)
        self._convert_wavelengths(model)
        self._convert_ray_aiming(model)
        self._warn_pickups_solves()
        self._convert_surfaces(model)
        return model

    # ------------------------------------------------------------------
    # Aperture
    # ------------------------------------------------------------------

    def _convert_aperture(self, model: ZemaxDataModel) -> None:
        ap = self._optic.aperture
        if ap is None:
            return
        operand = _AP_TYPE_TO_OPERAND.get(ap.ap_type)
        if operand is None:
            warnings.warn(
                f"Unknown aperture type '{ap.ap_type}'; skipping aperture export.",
                UserWarning,
                stacklevel=3,
            )
            return
        model.aperture[ap.ap_type] = float(ap.value)

    def _convert_apodization(self, model: ZemaxDataModel) -> None:
        """Convert a Gaussian apodization, and warn about any other one.

        This is the inverse of the conversion in the reader: Zemax's amplitude
        ``exp(-G * rho**2)`` is the intensity ``exp(-rho**2 / (2 * sigma**2))``
        of ``GaussianApodization`` for ``G = 1 / (4 * sigma**2)``.
        """
        apodization = self._optic.apodization
        if type(apodization) is GaussianApodization:
            factor = 1.0 / (4.0 * float(apodization.sigma) ** 2)
            model.apodization = {"type": 1, "factor": factor}
        else:
            warn_apodization(self._optic, ".zmx")

    # ------------------------------------------------------------------
    # Fields
    # ------------------------------------------------------------------

    def _convert_fields(self, model: ZemaxDataModel) -> None:
        field_type = field_type_string(self._optic)
        ftyp_int = _FIELD_TYPE_TO_FTYP.get(field_type, 0)

        fields = self._optic.fields
        n = fields.num_fields

        x_vals = [float(f.x) for f in fields]
        y_vals = [float(f.y) for f in fields]

        # Vignetting — try vx/vy, fallback to zeros
        try:
            vcx = [float(f.vx) for f in fields]
            vcy = [float(f.vy) for f in fields]
        except AttributeError:
            vcx = [0.0] * n
            vcy = [0.0] * n

        model.fields = {
            "num_fields": n,
            "type": field_type,
            "ftyp_int": ftyp_int,
            "object_space_telecentric": bool(self._optic.obj_space_telecentric),
            "x": x_vals,
            "y": y_vals,
            "weights": [float(f.weight) for f in fields],
            "vignette_compress_x": vcx,
            "vignette_compress_y": vcy,
            "vignette_decenter_x": [0.0] * n,
            "vignette_decenter_y": [0.0] * n,
            "vignette_tangent_angle": [0.0] * n,
        }

    # ------------------------------------------------------------------
    # Wavelengths
    # ------------------------------------------------------------------

    def _convert_wavelengths(self, model: ZemaxDataModel) -> None:
        wls = self._optic.wavelengths
        data: list[float] = []
        primary_index = 0
        for i, w in enumerate(wls):
            data.append(float(w.value))
            if w.is_primary:
                primary_index = i

        model.wavelengths = {
            "data": data,
            "weights": [float(w.weight) for w in wls],
            "num_wavelengths": len(data),
            "primary_index": primary_index,
        }

    # ------------------------------------------------------------------
    # Ray aiming
    # ------------------------------------------------------------------

    def _convert_ray_aiming(self, model: ZemaxDataModel) -> None:
        """Ask for real ray aiming if the lens aims its rays at the real stop.

        The "paraxial" mode of Optiland aims at the paraxial entrance pupil,
        which is Zemax without ray aiming. The other modes aim real rays.
        """
        mode = self._optic.ray_tracer.ray_aiming_config["mode"]
        model.ray_aiming = "off" if mode == "paraxial" else "real"

    # ------------------------------------------------------------------
    # Pickups / Solves warning
    # ------------------------------------------------------------------

    def _warn_pickups_solves(self) -> None:
        warn_surface_coatings(self._optic, ".zmx")
        warn_pickups_solves(self._optic, ".zmx")

    # ------------------------------------------------------------------
    # Surfaces
    # ------------------------------------------------------------------

    def _convert_surfaces(self, model: ZemaxDataModel) -> None:
        """Iterate optic surfaces and populate model.surfaces.

        A surface with a tilt or decenter goes between two synthetic COORDBRK
        entries. The first moves to the surface, and the second moves back to
        the axis before it travels the thickness, because Optiland places the
        next surface from the axis and not from the tilted surface.
        """
        glass_catalogs: list[str] = []
        output_idx = 0
        cb_handler = CoordinateBreakSurfaceHandler()
        last = len(self._optic.surfaces) - 1

        for i, (surface, spacing) in enumerate(
            zip(self._optic.surfaces, self._thicknesses(), strict=True)
        ):
            optiland_type = self._resolve_geometry_type(surface, output_idx)
            thickness = "INFINITY" if math.isinf(spacing) else spacing
            offsets = self._coordinate_break_values(surface.geometry.cs)
            # The place and tilt of a surface infinitely far away mean nothing.
            has_break = any(abs(v) > 1e-12 for v in offsets) and math.isfinite(spacing)

            if has_break:
                dx, dy, rx, ry, rz = offsets
                model.surfaces[output_idx] = cb_handler.format_cs(
                    dx=dx, dy=dy, dz=0.0, rx_deg=rx, ry_deg=ry, rz_deg=rz
                )
                output_idx += 1

            raw = self._encode_surface_body(
                surface, optiland_type, output_idx, glass_catalogs
            )
            # The file ends with the image surface, so nothing returns from it.
            returns = has_break and i != last
            raw["DISZ"] = 0.0 if returns else thickness
            model.surfaces[output_idx] = raw
            output_idx += 1

            if returns:
                # The other order flag makes this the exact inverse.
                model.surfaces[output_idx] = cb_handler.format_cs(
                    dx=-dx,
                    dy=-dy,
                    dz=thickness,
                    rx_deg=-rx,
                    ry_deg=-ry,
                    rz_deg=-rz,
                    order=1,
                )
                output_idx += 1

        if glass_catalogs:
            # Unique catalog names, preserving order
            model.glass_catalogs = list(dict.fromkeys(glass_catalogs))

    def _thicknesses(self) -> list[float]:
        """Return the thickness to write for each surface.

        Nothing follows the last surface, so it keeps its own thickness.
        """
        surfaces = list(self._optic.surfaces)
        if not surfaces:
            return []
        last = float(be.atleast_1d(be.array(surfaces[-1].thickness)).ravel()[0])
        return [*vertex_spacings(self._optic), last]

    def _resolve_geometry_type(self, surface: Any, output_idx: int) -> str:
        """Map a surface's geometry to a Zemax-supported Optiland type string."""
        geom_str = str(surface.geometry)
        interaction_type = surface.interaction_model.interaction_type
        if interaction_type == "thin_lens":
            optiland_type = "paraxial"
        else:
            optiland_type = _GEOM_STR_TO_TYPE.get(geom_str)
        if optiland_type is None:
            raise NotImplementedError(
                f"Surface {output_idx}: geometry type '{geom_str}' "
                "is not supported by the Zemax writer."
            )
        if interaction_type not in ("refractive_reflective", "thin_lens"):
            # The base shape alone would save a surface without its power.
            raise NotImplementedError(
                f"Surface {output_idx}: interaction type '{interaction_type}' "
                "is not supported by the Zemax writer."
            )
        return optiland_type

    @staticmethod
    def _coordinate_break_values(
        cs: CoordinateSystem,
    ) -> tuple[float, float, float, float, float]:
        """Return the COORDBRK of order 0 that moves from the axis to a surface.

        Such a break decenters, then tilts about x, the new y and the new z.
        Optiland tilts about the fixed x, y and z axes, so the angles of a
        surface with more than one tilt differ between the two.

        Args:
            cs: The coordinate system of the surface.

        Returns:
            The x and y decenters, and the x, y and z tilts in degrees.
        """
        position, matrix = cs.get_effective_transform()
        tilts = Rotation.from_matrix(be.to_numpy(matrix)).as_euler("XYZ", degrees=True)
        rx, ry, rz = (float(tilt) for tilt in tilts)
        return float(position[0]), float(position[1]), rx, ry, rz

    def _encode_surface_body(
        self,
        surface: Any,
        optiland_type: str,
        output_idx: int,
        glass_catalogs: list[str],
    ) -> dict[str, Any]:
        """Build the raw Zemax surface dict for a single optic surface."""
        handler = get_handler_for_optiland_type(optiland_type)
        try:
            raw = handler.format(surface)
        except NotImplementedError as exc:
            raise NotImplementedError(f"Surface {output_idx}: {exc}") from None

        if surface.is_stop:
            raw["STOP"] = True

        # Semi-aperture (DIAM)
        # For float_by_stop_size aperture, the stop surface must carry DIAM,
        # which is a semi-diameter; the aperture value is the full diameter.
        ap = self._optic.aperture
        if surface.is_stop and ap is not None and ap.ap_type == "float_by_stop_size":
            raw["DIAM"] = float(ap.value) / 2.0
        elif surface.semi_aperture is not None:
            raw["DIAM"] = float(surface.semi_aperture)

        # Physical aperture (CLAP)
        if surface.aperture is not None:
            raw["CLAP"] = surface.aperture

        # Glass — check the reflective flag first (mirror)
        is_reflective = getattr(
            getattr(surface, "interaction_model", None), "is_reflective", False
        )
        glass_entry = self._format_glass(
            surface.material_post, output_idx, glass_catalogs, is_reflective
        )
        if glass_entry is not None:
            raw["GLAS"] = glass_entry

        return raw

    def _format_glass(
        self,
        mat: Any,
        surf_idx: int,
        glass_catalogs: list[str],
        is_reflective: bool = False,
    ) -> dict[str, Any] | None:
        """Build a GLAS operand dict for a material.

        Args:
            mat: The surface material (post).
            surf_idx: Output surface index (used in warnings).
            glass_catalogs: Mutable list to accumulate catalog names.
            is_reflective: True if the surface is a reflective (mirror) surface.

        Returns:
            A dict with keys ``name`` and optionally ``catalog``,
            or None for air.

        Raises:
            NotImplementedError: If the format cannot hold the material.
        """
        # Mirror surface — detected via interaction_model.is_reflective. This must
        # precede the air check: the material following a mirror is the ambient
        # medium, so is_air() is True for a mirror in air.
        if is_reflective:
            return {"name": "MIRROR"}

        reject_unsupported_ideal_absorption(mat)
        if isinstance(mat, DataMaterial):
            raise NotImplementedError(
                "This writer cannot preserve DataMaterial optical data; use native JSON"
            )

        if is_air(mat):
            return None

        # Mirror material string fallback
        if isinstance(mat, str) and mat.lower() == "mirror":
            return {"name": "MIRROR"}

        # Catalog glass. The reader resolves names strictly against GCAT, so
        # a Material without a reference exports the glass catalog and name
        # it resolved to; nd/vd let the reader pick between catalogs or model
        # the glass if neither is found.
        if isinstance(mat, Material):
            row = getattr(mat, "material_data", None) or {}
            is_glass = str(row.get("group", "")).lower() == "glass"
            catalog = mat.reference or (row.get("catalog_dir") if is_glass else None)
            # The file stem is the bare glass name ("N-BK7"); the name column
            # can carry a catalog suffix ("N-BK7 (SCHOTT)").
            stem = row.get("filename_no_ext")
            name = stem if is_glass and stem else mat.name
            n_d, v_d = compute_abbe_number(mat, WL_D)
            entry = {"name": name.upper(), "n": n_d, "V": v_d}
            if catalog:
                entry["catalog"] = catalog.upper()
                glass_catalogs.append(entry["catalog"])
            return entry

        # A glass read from an AGF catalog exports under that catalog.
        if isinstance(mat, AGFMaterial):
            n_d, v_d = compute_abbe_number(mat, WL_D)
            entry = {"name": mat.name.upper(), "n": n_d, "V": v_d}
            if mat.catalog:
                entry["catalog"] = mat.catalog.upper()
                glass_catalogs.append(entry["catalog"])
            return entry

        # AbbeMaterial or any other material -> MODEL glass
        n_d, v_num = compute_abbe_number(mat, WL_D, math.nan, math.nan)

        mat_name = getattr(mat, "name", type(mat).__name__)
        if math.isnan(n_d) or math.isnan(v_num):
            # A model glass is defined by its visible indices alone.
            raise NotImplementedError(
                f"Surface {surf_idx}: glass '{mat_name}' has no index at the d, F "
                "and C lines, so it cannot be written as a Zemax model glass; "
                "use native JSON"
            )
        warnings.warn(
            f"Surface {surf_idx}: glass '{mat_name}' has no Zemax catalog entry; "
            f"writing as MODEL glass (n={n_d:.6f}, V={v_num:.2f}). "
            "Round-trip fidelity is not guaranteed.",
            UserWarning,
            stacklevel=4,
        )
        entry = {"name": "MODEL", "n": n_d, "V": v_num}
        if isinstance(mat, ModelMaterial):
            entry["dPgF"] = float(mat.dPgf)
        return entry
