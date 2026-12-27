ISO 10110 Drawings
==================

This section covers the ISO 10110 fabrication-drawing generator of the Optiland package.
Starting from an :class:`~optiland.optic.optic.Optic`, it infers the lens elements,
lets you attach surface- and element-level fabrication tolerances (form error, centration,
surface imperfections, coatings, glass quality, title-block data) and renders one
drawing sheet per element to PDF, PNG or DXF.

PDF and PNG output need no extra dependencies. DXF output requires the optional
``ezdxf`` package, available through the ``manufacturing`` extra
(``pip install optiland[manufacturing]``).

In a DXF file the lens is at true size in model space, so lengths measured in CAD are
the real ones, and the dimensions are native dimension objects. Print from the
``Sheet`` layout to get the paper size and scale stated in the title block.

The lens is drawn at the ``diameter`` of its element specification. Without one, the
largest surface aperture is used, and without apertures the traced
beam of all fields, with no mounting margin. A ``UserWarning`` tells you when the lens
cannot be made as drawn: its surfaces cross inside the diameter, a clear aperture is
larger than the diameter, or a polynomial asphere turns sharply outside its clear
aperture.

The specification table states the width of the protective chamfer on the outer
surfaces. Without a ``chamfer`` in the surface specification this is the ISO 10110-11
default for the element size. ``sharp_edge=True`` marks an edge that must stay sharp.

Default tolerances in the title block and default chamfer widths come from Table 1 of
ISO 10110-11:2016, and the title block names that edition. To use other values, such
as those of a later edition, set ``general_tolerances`` in the element specification.

.. note::

   Element inference groups surfaces by glass/air transitions. Reflective
   (mirror) surfaces and images immersed in a non-air medium are not supported
   yet and emit a ``UserWarning``.

.. autosummary::
   :toctree: iso10110/
   :caption: ISO 10110 Modules

   iso10110.spec
   iso10110.report
   iso10110.drawing
   iso10110.elements
   iso10110.notation
   iso10110.style
