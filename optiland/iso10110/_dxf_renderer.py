"""ISO 10110 element drawing — DXF (ezdxf) renderer."""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.iso10110._base_renderer import _BaseRenderer
from optiland.iso10110._geometry import _LAMBDA_R, _tol_plain

if TYPE_CHECKING:
    from optiland.iso10110._dimension import _LinearDimension

# DXF layers
L_BORDER = "BORDER"
L_OUTLINE = "OUTLINE"
L_AXIS = "AXIS"
L_CEMENT = "CEMENT"
L_DIMS = "DIMS"
L_CALLOUT = "CALLOUT"
L_TABLE = "TABLE"
L_VIEWPORT = "VIEWPORT"


# Name of the paper-space tab that prints the sheet at its stated scale
SHEET_LAYOUT = "Sheet"

_DIMSTYLE = "ISO10110"
_DIMSTYLE_VALUES = {
    "dimtxt": 2.5,
    "dimasz": 2.5,
    "dimexo": 0.0,  # the extension lines start where the layout puts them
    "dimexe": 1.5,
    "dimgap": 0.5,
    "dimdec": 2,
    "dimzin": 0,  # keep trailing zeros
    "dimdsep": ord("."),
    "dimtih": 0,
    "dimtoh": 0,
    "dimtmove": 2,  # text may be placed freely, without a leader
}
# Average character width relative to the text height
_CHAR_WIDTH = 0.8


class _DxfRenderer(_BaseRenderer):
    """Renders a single element ISO 10110 drawing into an ezdxf document.

    Isolated from matplotlib logic: all layout lives in :class:`_BaseRenderer`,
    this class only implements the DXF drawing primitives.

    Args:
        style: :class:`~optiland.iso10110.style.DrawingStyle` font-size scale
            factors and border margin. Defaults to ``DrawingStyle()``.
    """

    _msp = None

    def render(self, doc) -> None:
        """Populate *doc* (an ezdxf Drawing) with the element drawing.

        Model space holds the whole sheet with the lens at its true size, so
        lengths measured in CAD are the real ones; the frame, tables and text
        are scaled to match. The ``Sheet`` layout shows it on the paper size
        at the scale stated in the title block.
        """
        self._setup_layers(doc)
        msp = doc.modelspace()
        self._msp = msp
        self._dimensions: list[_LinearDimension] = []
        self._draw_borders()
        self._draw_reference_annotation()
        self._draw_efl_annotation()
        n = len(self.element.surfaces)
        sa_e = self._geo.sa_max
        top_f = self._geo.rim_at(0, +1, sa_e)
        top_r = self._geo.rim_at(n - 1, +1, sa_e)
        bot_r = self._geo.rim_at(n - 1, -1, sa_e)
        phys_d = self._draw_dimension_lines(sa_e, top_f, top_r, bot_r)
        self._draw_title_block(phys_d)
        self._draw_spec_table()
        self._draw_axes()
        self._draw_aperture_brackets()
        self._draw_surface_finish_callouts(sa_e)
        self._draw_sharp_edge_symbols()

        for entity in msp:
            entity.scale_uniform(self.model_per_sheet)
        self._dxf_lens(msp)
        self._setup_dimstyle(doc)
        for dim in self._dimensions:
            self._add_dimension(dim)
        self._setup_sheet_layout(doc)

    @property
    def model_per_sheet(self) -> float:
        """Model-space length (true mm) of one sheet mm."""
        return 1.0 / self._geo.scale

    def _to_model(self, point) -> tuple[float, float]:
        """Convert a point from sheet mm to model space."""
        k = self.model_per_sheet
        return float(point[0]) * k, float(point[1]) * k

    # ── primitives ──────────────────────────────────────────────────────────

    _plain_text = True

    # role -> DXF layer, for the panel (rect/line) and circle primitives
    _PANEL_ROLE_LAYER = {
        "table": L_TABLE,
        "title": L_BORDER,
        "dims": L_DIMS,
        "sheet_border_outer": L_BORDER,
        "sheet_border_inner": L_BORDER,
        "aperture_bracket": L_DIMS,
    }
    # role -> explicit lineweight override (None = use the layer's own default)
    _PANEL_ROLE_LINEWEIGHT = {"sheet_border_inner": 50}
    _CIRCLE_ROLE_LAYER = {"lambda_symbol": L_TABLE, "projection_symbol": L_BORDER}

    def _prim_rect(self, x: float, y: float, w: float, h: float, *, role: str) -> None:
        dxfattribs = {"layer": self._PANEL_ROLE_LAYER[role]}
        lw = self._PANEL_ROLE_LINEWEIGHT.get(role)
        if lw is not None:
            dxfattribs["lineweight"] = lw
        self._msp.add_lwpolyline(
            [(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
            close=True,
            dxfattribs=dxfattribs,
        )

    def _prim_hline(self, x0: float, x1: float, y: float, *, role: str) -> None:
        self._msp.add_line(
            (x0, y), (x1, y), dxfattribs={"layer": self._PANEL_ROLE_LAYER[role]}
        )

    def _prim_vline(self, x: float, y0: float, y1: float, *, role: str) -> None:
        self._msp.add_line(
            (x, y0), (x, y1), dxfattribs={"layer": self._PANEL_ROLE_LAYER[role]}
        )

    def _prim_line(
        self, p1: tuple[float, float], p2: tuple[float, float], *, role: str
    ) -> None:
        if role == "surface_finish_symbol":
            self._msp.add_line(p1, p2, dxfattribs={"layer": L_CALLOUT})
            return
        if role == "rotational_axis":
            # Visually distinct from the optical axis (dash-double-dot) so the
            # two lines can be told apart when offset — ISO 128 §3.2 type 04.1.
            lt_rot = "DASHDOT"
            if lt_rot not in self._msp.doc.linetypes:
                self._msp.doc.linetypes.add(lt_rot, pattern=[8.0, -2.0, 1.0, -2.0])
            self._msp.add_line(p1, p2, dxfattribs={"layer": L_AXIS, "linetype": lt_rot})
            return
        # "projection_axis" / "optical_axis": rely on the AXIS layer's own
        # "OPTICAL" dash-dot linetype rather than a per-entity dash pattern.
        self._msp.add_line(p1, p2, dxfattribs={"layer": L_AXIS})

    _POLYGON_ROLE_LAYER = {
        "projection_symbol": L_BORDER,
        "surface_finish_symbol": L_CALLOUT,
    }

    def _prim_polygon(self, points: list[tuple[float, float]], *, role: str) -> None:
        self._msp.add_lwpolyline(
            points, close=True, dxfattribs={"layer": self._POLYGON_ROLE_LAYER[role]}
        )

    def _prim_curve(self, points: list[tuple[float, float]], *, role: str) -> None:
        # No native Bezier here: straight line from the first to the last
        # point, matching the DXF renderer's original approximation.
        self._msp.add_line(points[0], points[-1], dxfattribs={"layer": L_CALLOUT})

    _HALIGN = {"left": 0, "center": 4, "right": 2}
    _VALIGN = {"bottom": 1, "center": 2, "top": 3}

    # role -> (height_base, style_scale_attr, layer)
    _TEXT_ROLE_STYLE: dict[str, tuple] = {
        "table_header": (2.0, "table_header_scale", L_TABLE),
        "table_body": (2.0, "table_body_scale", L_TABLE),
        "table_body_coating": (2.0, "table_body_scale", L_TABLE),
        "lambda_symbol": (_LAMBDA_R * 1.4, "lambda_symbol_scale", L_TABLE),
        "title_field_label": (1.8, "title_label_scale", L_BORDER),
        "title_field_value": (2.5, "title_value_scale", L_BORDER),
        "title_label_muted": (1.8, "title_label_scale", L_BORDER),
        "title_notes_value": (2.0, "title_notes_scale", L_BORDER),
        "title_general_tol": (1.8, "title_general_tol_scale", L_BORDER),
        "dim_ct": (2.5, "dimension_scale", L_DIMS),
        "dim_od": (2.5, "dimension_scale", L_DIMS),
        "dim_et": (2.5, "dimension_scale", L_DIMS),
        "dim_component": (2.0, "component_dimension_scale", L_DIMS),
        "reference_note": (1.8, "reference_note_scale", L_BORDER),
        "efl_annotation": (2.5, "efl_annotation_scale", L_BORDER),
        "axis_label": (2.0, "axis_label_scale", L_AXIS),
        "axis_surface_label": (2.0, "surface_label_scale", L_AXIS),
        "sharp_edge_symbol": (3.0, "symbol_annotation_scale", L_CALLOUT),
        "aperture_bracket_label": (2.0, "axis_label_scale", L_DIMS),
        "surface_finish_label": (2.0, "surface_label_scale", L_CALLOUT),
    }

    def _prim_text(
        self, pos: tuple[float, float], s: str, *, ha: str, va: str, role: str
    ) -> None:
        height_base, scale_attr, layer = self._TEXT_ROLE_STYLE[role]
        height = height_base * getattr(self.style, scale_attr)

        if role == "title_general_tol":
            # DXF TEXT has no multi-line support: split on the shared "\n"
            # into one single-line entity per line, stacked 2.4 mm apart
            # around the same anchor the matplotlib renderer centers its one
            # multi-line text block on.
            lines = s.split("\n")
            for i, line in enumerate(lines):
                dy = ((len(lines) - 1) / 2 - i) * 2.4
                if dy > 0:
                    line_va = "bottom"
                elif dy < 0:
                    line_va = "top"
                else:
                    line_va = "center"
                p = (pos[0], pos[1] + dy)
                self._msp.add_text(
                    line,
                    dxfattribs={
                        "layer": layer,
                        "height": height,
                        "insert": p,
                        "halign": 4,
                        "valign": self._VALIGN[line_va],
                        "align_point": p,
                    },
                )
            return

        # The coating text is DXF-vertically-centered on the lambda circle
        # rather than top-aligned to the row like the matplotlib renderer —
        # a deliberate per-format tuning difference, not shared layout.
        if role == "table_body_coating":
            pos = (pos[0], pos[1] - _LAMBDA_R)
            va = "center"

        halign = self._HALIGN[ha]
        valign = self._VALIGN[va]
        dxfattribs = {
            "layer": layer,
            "height": height,
            "insert": pos,
            "halign": halign,
            "valign": valign,
            # Mandatory for every alignment but left/baseline, which no text
            # here uses: CAD programs place the text at this point.
            "align_point": pos,
        }
        self._msp.add_text(s, dxfattribs=dxfattribs)

    def _prim_circle(self, center: tuple[float, float], r: float, *, role: str) -> None:
        self._msp.add_circle(
            center, r, dxfattribs={"layer": self._CIRCLE_ROLE_LAYER[role]}
        )

    def _tol_fmt(self, tol) -> str:
        return _tol_plain(tol)

    def _fmt_line(self, s: str) -> str:
        # DXF R2010: strip mathtext markers and replace ∞ with "inf" for broad
        # viewer compatibility. κ (U+03BA) and other BMP characters are left
        # intact — ezdxf encodes them correctly in R2010 TEXT entities.
        return s.replace("∞", "inf").replace("$", "")

    def _fmt_dim_text(self, value: str, tol_m: str) -> str:
        return f"{value}{tol_m}"

    def _axis_margin_mm(self) -> float:
        return 17.0

    def _draw_dimension(self, dim: _LinearDimension) -> None:
        # DIMENSION entities carry their own scale factor, so they are created
        # in model units by _add_dimension() instead of being scaled with the
        # rest of the sheet.
        self._dimensions.append(dim)

    # ── model units, dimensions and paper space ─────────────────────────────

    def _setup_dimstyle(self, doc) -> None:
        """Create the dimension style; its sizes are in sheet mm.

        The values are repeated as header variables because some programs,
        such as LibreCAD, redraw dimensions from those and ignore the style.
        """
        style = doc.dimstyles.new(_DIMSTYLE)
        for name, value in _DIMSTYLE_VALUES.items():
            style.set_dxf_attrib(name, value)
            doc.header[f"${name.upper()}"] = value
        style.dxf.dimscale = doc.header["$DIMSCALE"] = self.model_per_sheet
        doc.header["$DIMSTYLE"] = _DIMSTYLE

    def _add_dimension(self, dim: _LinearDimension) -> None:
        """Add *dim* as a DIMENSION entity that measures the lens outline."""
        p1, p2 = (self._to_model(p) for (p, _) in dim.witness)
        # "<>" is the live measurement, so the label follows later edits
        text = f"{dim.prefix}<>{dim.tolerance}{dim.suffix}"

        height = self._text_height_mm(dim.text_role)
        # DIMENSION text is positioned by its centre
        x, y = dim.label_pos
        if dim.ha == "left":
            shown = text.replace("<>", f"{dim.value:.2f}")
            x += len(shown) * height * _CHAR_WIDTH / 2
        y += {"top": -height / 2, "center": 0.0, "bottom": height / 2}[dim.va]

        self._msp.add_linear_dim(
            base=self._to_model(dim.line[0]),
            p1=p1,
            p2=p2,
            location=self._to_model((x, y)),
            text=text,
            angle=90 if dim.is_vertical else 0,
            text_rotation=0,
            dimstyle=_DIMSTYLE,
            override={"dimtxt": height},
            dxfattribs={"layer": L_DIMS},
        ).render()

    def _setup_sheet_layout(self, doc) -> None:
        """Set up the views: model space, and the to-scale paper layout."""
        k = self.model_per_sheet
        center = (self.pw / 2, self.ph / 2)
        # Linetype patterns are defined in sheet mm and live in model space
        doc.header["$LTSCALE"] = k
        doc.header["$PSLTSCALE"] = 0
        doc.set_modelspace_vport(self.ph * k * 1.05, self._to_model(center))

        doc.layouts.rename("Layout1", SHEET_LAYOUT)
        sheet = doc.layout(SHEET_LAYOUT)
        sheet.page_setup(size=(self.pw, self.ph), margins=(0, 0, 0, 0), units="mm")
        sheet.dxf.layout_flags &= ~1  # PSLTSCALE off, see above
        sheet.add_viewport(
            center=center,
            size=(self.pw, self.ph),
            view_center_point=self._to_model(center),
            view_height=self.ph * k,
            dxfattribs={"layer": L_VIEWPORT},
        )

    # ── layers ──────────────────────────────────────────────────────────────

    def _setup_layers(self, doc):
        lays = doc.layers
        # The default CAD line font has no Greek letters, primes or dashes
        doc.styles.get("Standard").dxf.font = "arial.ttf"

        def _a(name, color, lw):
            if name not in lays:
                lays.add(name, color=color, lineweight=lw)

        _a(L_BORDER, 7, 25)
        _a(L_OUTLINE, 7, 50)
        _a(L_AXIS, 8, 13)
        _a(L_CEMENT, 7, 13)
        _a(L_DIMS, 7, 13)
        _a(L_CALLOUT, 7, 13)
        _a(L_TABLE, 7, 13)
        _a(L_VIEWPORT, 8, 13)
        lays.get(L_VIEWPORT).dxf.plot = 0  # the viewport frame is not printed

        # Optical axis: ISO 128-20 dash-double-dot linetype matching mpl renderer.
        # "OPTICAL" is a private name to avoid conflict with the standard AutoCAD
        # "CENTER" (dash-single-dot) definition.
        lt = "OPTICAL"
        if lt not in doc.linetypes:
            doc.linetypes.add(lt, pattern=[8.0, -2.0, 1.0, -2.0, 1.0, -2.0])
        lays.get(L_AXIS).dxf.linetype = lt

    # ── optical axis ────────────────────────────────────────────────────────

    # ── lens outline ────────────────────────────────────────────────────────

    def _dxf_lens(self, msp):
        geo = self._geo
        surfs = self.element.surfaces
        n = len(surfs)
        sa_e = geo.sa_max

        def _dxf_curve_sa(si, sa_val):
            return [self._to_model(p) for p in geo.curve_at(si, sa_val)]

        front = _dxf_curve_sa(0, sa_e)
        rear = _dxf_curve_sa(n - 1, sa_e)
        top_r = self._to_model(geo.rim_at(n - 1, +1, sa_e))
        bot_f = self._to_model(geo.rim_at(0, -1, sa_e))
        outline = front + [top_r] + list(reversed(rear)) + [bot_f]
        msp.add_lwpolyline(
            outline, close=True, dxfattribs={"layer": L_OUTLINE, "lineweight": 50}
        )
        for i in range(1, n - 1):
            msp.add_lwpolyline(
                _dxf_curve_sa(i, sa_e),
                dxfattribs={"layer": L_CEMENT, "lineweight": 25},
            )

        # ISO 128-50 optical glass hatch — alternating 45° / 135° per component
        # (ISO 128-50 §4.2.3: adjacent components must be hatched in opposite
        # directions so cement interfaces are visually distinguishable).
        n_comps = self.element.num_components
        try:
            for _k in range(n_comps):
                _cf = _dxf_curve_sa(_k, sa_e)
                _cr = _dxf_curve_sa(_k + 1, sa_e)
                _tr = self._to_model(geo.rim_at(_k + 1, +1, sa_e))
                _bl = self._to_model(geo.rim_at(_k, -1, sa_e))
                _comp_outline = _cf + [_tr] + list(reversed(_cr)) + [_bl]
                _h = msp.add_hatch(color=150, dxfattribs={"layer": L_OUTLINE})
                _angle = 0 if _k % 2 == 0 else 90  # 45° or 135° (ANSI31 base is 45°)
                _h.set_pattern_fill("ANSI31", scale=self.model_per_sheet, angle=_angle)
                _h.paths.add_polyline_path(_comp_outline, is_closed=True)
        except Exception:
            pass
