File IO
=======

The ``optiland.fileio`` package saves and loads optical systems. It supports the
native Optiland JSON format, as well as Zemax (``.zmx``), CODE V (``.seq``) and
OSLO (``.len``) files. :doc:`/zemax_import` explains how glasses are resolved, and
:doc:`/oslo_import` lists which OSLO commands are supported.

Zemax and CODE V export reject an ``IdealMaterial`` with nonzero extinction
before opening the destination file, because their current glass encodings do
not preserve that absorption. Save the native JSON format to retain it.
The shared writer air classifier requires exactly unit index and zero extinction;
a small refractive-index difference is still an optical property.

STEP export
-----------

``save_step_file`` writes the lenses as solid bodies for CAD programs. It needs no
extra dependencies.

.. code-block:: python

   from optiland.fileio import save_step_file

   save_step_file(lens, "lens.step")
   save_step_file(lens, "first.step", elements=[0], diameters={0: 25.4})

The file is an assembly of the lenses. A single lens is a part, and a cemented doublet or
triplet is a subassembly with one part per piece of glass. Each has its own coordinate
system, with the origin at the vertex of its first surface and z along the optical axis.

``lens_0`` is element 0, ``lens_1_0`` is the first piece of a cemented element 1, and the
face ``surface_3`` is ``lens.surfaces[3]``. Each part has its glass and, where the catalog
gives it, its density as STEP material properties. The material description adds the maker
and the glass code, such as ``SCHOTT N-BK7, glass code 517642``. If several makers sell a
glass of that name, the maker is left out unless the material was made with a
``catalog``.

To choose the name of a part, set ``glass_name`` on the surface where its glass starts. The
name is saved with the lens and moves with the glass when the lens is flipped:

.. code-block:: python

   lens.surfaces.add(index=1, radius=60, thickness=6, material="N-BK7", glass_name="crown")
   lens.surfaces[2].glass_name = "flint"

Planes, spheres and conics are exact, and other rotationally symmetric surfaces are
splines within 1 nm of the sag. Lens diameters come from the apertures on the surfaces.
The lens is round, so a rectangular aperture gives the circle around it. Without an
aperture, the lens is just wide enough for the traced beam, with no mounting margin,
so set apertures or pass ``diameters`` for parts that will be made.

Both outer edges of a lens have a protective chamfer, by default as wide as the middle
of the ISO 10110-11 range for its diameter. The chamfer is cut from the lens diameter, so
leave a margin if the beam must not touch it. Pass ``chamfers=0`` for sharp edges, or set
the width in mm by surface index:

.. code-block:: python

   save_step_file(lens, "lens.step", chamfers={1: 0.3, 2: 0})

For the design of a mount, ``reference_geometry=True`` adds an assembly with the stop and
the image as sheets, and a circle around the beam on each outer lens surface. All of them
are as wide as the traced beam:

.. code-block:: python

   save_step_file(lens, "lens.step", reference_geometry=True)

Mirrors are left out of the file, and a lens that light passes twice by way of a mirror is
in it once. A lens with a freeform or cylindrical surface, with a mirror on the glass
itself, or with surfaces tilted relative to each other raises an error.

.. autosummary::
   :toctree: generated
   :nosignatures:

   optiland.fileio.load_optiland_file
   optiland.fileio.save_optiland_file
   optiland.fileio.zemax
   optiland.fileio.codev
   optiland.fileio.oslo
   optiland.fileio.step
