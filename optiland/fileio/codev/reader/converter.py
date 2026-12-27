"""CODE V to Optic Converter

Converts a CodeVDataModel into an Optiland Optic object. This module also
provides the ``load_codev_file`` entry point for the reader path.

Kramer Harrison, 2026
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import optiland.backend as be
from optiland.fields.field_types import AngleField
from optiland.fileio.base import BaseOpticReader
from optiland.fileio.codev.model import CodeVDataModel
from optiland.fileio.codev.reader._decenters import surface_poses
from optiland.fileio.codev.reader.parser import CodeVDataParser
from optiland.optic import Optic

# Map from CODE V aperture key to Optiland aperture type
_APERTURE_KEY_MAP: dict[str, str] = {
    "EPD": "EPD",
    "FNO": "imageFNO",
    "NAO": "objectNA",
}


def _object_na_of_fno(optic: Optic, fno: float) -> float:
    """Return the object-space NA whose image cone has a given F-number.

    The F-number is that of the paraxial marginal ray in image space, with the
    slope ``1 / (2 * fno)``. That slope is proportional to the slope of the ray
    at the axial object point, so one ray gives the ratio.

    Args:
        optic: A lens with a finite object, its surfaces and its wavelengths.
        fno: The F-number at the used conjugates.

    Returns:
        The numerical aperture in object space.

    Raises:
        ValueError: If no cone from the object has this F-number, as when the
            image is at infinity.
    """
    wavelength = optic.primary_wavelength
    path = optic.surfaces.build_paraxial_path()
    z_object = path.axial_positions.reshape(-1, 1)[0]
    _, u = optic.paraxial.trace_generic(0.0, 1.0, z_object, wavelength, path=path)
    slope_ratio = float(be.to_numpy(u).ravel()[-1])
    index = float(be.to_numpy(optic.object_surface.material_post.n(wavelength)).item())
    # The sine of the angle with the slope 1 / (2 * fno * slope_ratio).
    na = index / math.hypot(1.0, 2.0 * fno * slope_ratio)
    if not na < index:
        raise ValueError(
            f"FNO {fno:g}: this lens has no image cone with such an F-number; "
            "its image is at infinity, or the F-number is 0."
        )
    return na


class CodeVToOpticConverter(BaseOpticReader):
    """Converts a CodeVDataModel into an Optic object.

    Also implements BaseOpticReader so that the full pipeline (file load ->
    parsing -> conversion) can be triggered via ``read()``.

    Args:
        codev_data: A plain dict or CodeVDataModel containing the CODE V
            optical system data.

    Attributes:
        data: The CODE V data as a plain dict.
        optic: The Optic instance built by :py:meth:`convert`.
    """

    def __init__(self, codev_data: dict[str, Any] | CodeVDataModel):
        if isinstance(codev_data, CodeVDataModel):
            self.data = codev_data.to_dict()
        else:
            self.data = dict(codev_data)
        self.optic: Optic | None = None

    # ------------------------------------------------------------------
    # BaseOpticReader
    # ------------------------------------------------------------------

    def read(self, source: str) -> Optic:
        """Read a CODE V .seq file and return a fully-configured Optic.

        Args:
            source: Local file path to a .seq file.

        Returns:
            A configured Optic instance.
        """
        data_model = CodeVDataParser(source).parse()
        self.data = data_model.to_dict()
        return self.convert()

    # ------------------------------------------------------------------
    # Conversion
    # ------------------------------------------------------------------

    def convert(self) -> Optic:
        """Convert the stored CODE V data dict into an Optic object.

        Returns:
            The fully-configured Optic instance.
        """
        self.optic = Optic(self.data.get("name"))
        self._configure_surfaces()
        self._configure_wavelengths()
        self._configure_aperture()
        self._configure_fields()
        self._configure_telecentricity()
        return self.optic

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _configure_surfaces(self) -> None:
        """Configure all surfaces on the optic.

        All surfaces from the data model — including object (SO) and image
        (SI) — are added sequentially. The Optiland surface factory
        automatically creates an ObjectSurface for index 0.

        A lens without decenters is placed by its thicknesses. With a CODE V
        decenter or tilt, which also moves the surfaces after it, every surface
        is placed at its absolute position and orientation.
        """
        surfaces = self.data.get("surfaces", {})
        sto_index = self.data.get("sto_surface_index")

        # Ensure the first surface is an object-type surface.  Files that
        # contain only bare S lines (no SO / SI) need an implicit object.
        sorted_keys = sorted(surfaces.keys(), key=int)
        first_surf = surfaces[sorted_keys[0]] if sorted_keys else {}
        if first_surf.get("type", "standard") not in ("object",):
            implicit_obj: dict[str, Any] = {
                "type": "object",
                "radius": float(be.inf),
                "thickness": float(be.inf),
                "material": None,
                "is_stop": False,
                "conic": 0.0,
                "coefficients": [],
                "xde": 0.0,
                "yde": 0.0,
                "zde": 0.0,
                "ade": 0.0,
                "bde": 0.0,
                "cde": 0.0,
                "aperture": None,
            }
            # Renumber existing surfaces to make room for index 0
            new_surfaces: dict[int, dict[str, Any]] = {0: implicit_obj}
            for new_k, old_k in enumerate(sorted_keys, start=1):
                new_surfaces[new_k] = surfaces[old_k]
            surfaces = new_surfaces
            sorted_keys = sorted(surfaces.keys(), key=int)
            if sto_index is not None:
                sto_index += 1  # shift by 1 for the inserted object surface

        poses = surface_poses([surfaces[idx] for idx in sorted_keys])
        has_stop = any(sd.get("is_stop", False) for sd in surfaces.values())

        for surf_idx, idx in enumerate(sorted_keys):
            surf = surfaces[idx]
            # Apply explicit global stop reference (STO Sn)
            if sto_index is not None and surf_idx == sto_index:
                surf = dict(surf)
                surf["is_stop"] = True
                has_stop = True
            # Default stop: if no STO in file, surface 1 (first real surface)
            if not has_stop and surf_idx == 1:
                surf = dict(surf)
                surf["is_stop"] = True
            surface_params = self._build_surface_params(surf, surf_idx)
            if poses is None:
                self.optic.surfaces.add(**surface_params)
                continue
            # "thickness" and an absolute "z" exclude each other in add().
            thickness = surface_params.pop("thickness")
            self.optic.surfaces.add(**surface_params, **poses[surf_idx])
            self.optic.surfaces[surf_idx].thickness = thickness

    def _build_surface_params(
        self, surf: dict[str, Any], surf_idx: int
    ) -> dict[str, Any]:
        """Build the kwargs dict for ``optic.surfaces.add()``.

        Args:
            surf: Raw surface dict from the parser.
            surf_idx: Sequential surface index within the optic.

        Returns:
            Keyword-argument dict for ``optic.surfaces.add()``.
        """
        # Object and image surfaces map to "standard" in Optiland's factory.
        # (The factory creates ObjectSurface for index 0 automatically.)
        surf_type_cv = surf.get("type", "standard")
        if surf_type_cv in ("object", "image"):
            optiland_type = "standard"
        else:
            profile = surf.get("profile", "SPH")
            if surf.get("coefficients"):
                profile = "ASP"
            optiland_type = "even_asphere" if profile == "ASP" else "standard"

        material = surf.get("material") or "air"

        thickness = surf.get("thickness", 0.0)
        # Large object distances (≥ 1e10) represent optical infinity in CODE V
        if surf_type_cv == "object" and abs(float(thickness)) >= 1e10:
            thickness = float(be.inf)

        params: dict[str, Any] = {
            "index": surf_idx,
            "surface_type": optiland_type,
            "radius": surf.get("radius", float(be.inf)),
            "conic": surf.get("conic", 0.0),
            "thickness": thickness,
            "is_stop": surf.get("is_stop", False),
            "material": material,
        }

        # Is paraxial?
        if "mfl" in surf:
            params["surface_type"] = "paraxial"
            params["f"] = surf["mfl"]

        coefficients = surf.get("coefficients")
        if coefficients:
            # CODE V letter A is r**4; Optiland's coefficients[0] is the r**2 term.
            params["coefficients"] = [0.0, *coefficients]

        if surf.get("aperture") is not None:
            params["aperture"] = surf["aperture"]

        return params

    def _configure_aperture(self) -> None:
        """Configure the system aperture on the optic.

        ``FNO`` is the F-number at the used conjugates. ``imageFNO`` is
        ``|f2| / EPD``, which equals it only for an object at infinity. For a
        finite object the aperture is the object-space NA of the same cone.
        """
        aperture_data = {
            key: value
            for key, value in self.data.get("aperture", {}).items()
            if key != "TEL"
        }
        if not aperture_data:
            return

        if "NA" in aperture_data:
            raise NotImplementedError(
                "CODE V image-space numerical aperture (NA) is not yet "
                "supported in Optiland."
            )

        if "FNO" in aperture_data and not self.optic.object_surface.is_infinite:
            fno = float(aperture_data["FNO"])
            na = _object_na_of_fno(self.optic, fno)
            self.optic.set_aperture(aperture_type="objectNA", value=na)
            warnings.warn(
                f"FNO {fno:g} with an object at a finite distance is read as the "
                f"fixed object-space NA {na:.6g} that gives this F-number; a "
                "later change of the lens can change the F-number.",
                stacklevel=2,
            )
            return

        for cv_key, optiland_key in _APERTURE_KEY_MAP.items():
            if cv_key in aperture_data:
                self.optic.set_aperture(
                    aperture_type=optiland_key, value=float(aperture_data[cv_key])
                )
                return

        raise ValueError("No valid aperture type found in CODE V data.")

    def _configure_fields(self) -> None:
        """Configure the field group on the optic."""
        fields = self.data.get("fields", {})
        field_type = fields.get("type", "angle")
        self.optic.fields.set_type(field_type=field_type)

        field_x = fields.get("x", [0.0])
        field_y = fields.get("y", [0.0])
        weights = fields.get("weights", [])

        for k in range(len(field_y)):
            x = field_x[k] if k < len(field_x) else 0.0
            y = field_y[k]
            weight = weights[k] if k < len(weights) else 1.0
            self.optic.fields.add(x=float(x), y=float(y), weight=float(weight))

    def _configure_telecentricity(self) -> None:
        """Make the object space telecentric (TEL Y), if it can then be traced.

        Optiland launches telecentric beams only from a finite object, with
        field heights and an aperture that fixes the cone of light. With other
        settings this warns and leaves the lens as it is, so that it can still
        be traced.
        """
        if self.data.get("aperture", {}).get("TEL") != "Y":
            return
        aperture = self.optic.aperture
        if self.optic.object_surface.is_infinite:
            reason = "the object is at infinity"
        elif isinstance(self.optic.fields.field_definition, AngleField):
            reason = "the fields are angles"
        elif aperture is not None and not aperture.supports_telecentric:
            reason = f"the aperture type is '{aperture.ap_type}'"
        else:
            self.optic.obj_space_telecentric = True
            return
        warnings.warn(
            "The file has a telecentric object space (TEL Y), which Optiland "
            f"does not support when {reason}; the lens is loaded without it, and "
            "its chief rays are not parallel to the axis in object space.",
            stacklevel=2,
        )

    def _configure_wavelengths(self) -> None:
        """Configure the wavelength group on the optic."""
        wl_data = self.data.get("wavelengths", {})
        primary_idx = wl_data.get("primary_index", 0)
        weights = wl_data.get("weights", [])
        for idx, value in enumerate(wl_data.get("data", [])):
            weight = weights[idx] if idx < len(weights) else 1.0
            self.optic.wavelengths.add(
                value=float(value),
                is_primary=(idx == primary_idx),
                weight=float(weight),
            )
