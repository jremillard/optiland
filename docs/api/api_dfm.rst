Manufacturability Checks
========================

This section covers the design for manufacturability (DFM) checks. They measure every
lens, window, cemented group and mirror of a system and compare the results with limits
that optics manufacturers have published. Mounts are not checked.

.. code-block:: python

   from optiland.dfm import check_dfm
   from optiland.samples.objectives import CookeTriplet

   report = check_dfm(CookeTriplet())
   print(report)
   report.ok          # False if there is an error
   report.to_dict()   # plain data, for example for JSON

An **error** is a part that cannot exist as drawn or that is outside the published limit.
A **warning** is outside the preferred range, so it costs more or needs a talk with the
shop. A **note** is worth knowing. Each finding names its source. Limits differ between
shops and change with time, so a clean report does not replace a quotation.

What is checked
---------------

:func:`~optiland.dfm.available_rules` lists every rule:

- **Size and thickness**: diameter, center and edge thickness, aspect ratio, room outside
  the clear aperture, air gaps between lenses.
- **Spherical faces**: short, long and hard to measure radii, faces close to a flat or a
  hemisphere, nearly concentric faces, and whether the lens centers itself in a bell chuck.
- **Aspheres**: departure from the best-fit sphere and its slope, inflections, radius of a
  concave face against the polishing wheel, second-order term, size.
- **Molded parts**: thickness ratio, slope, weak faces, zone width, glass transition.
- **Glass**: availability, staining and thermal expansion from the catalog, and the
  thermal strain of cemented pairs.
- **Tolerances**: pass a :class:`~optiland.tolerancing.core.Tolerancing` problem as
  ``tolerancing``.

``report.not_checked`` lists what could not be decided, for example the stain class of a
model glass or the edge of a prism.

Diameters
---------

Many rules depend on the outside diameter of a part. It is, in this order,

1. the value in ``diameters``, by the number of the first surface of the part;
2. the largest physical aperture of its faces. Use ``apertures_are_edges=False`` if your
   apertures are clear apertures;
3. the beam of all fields and wavelengths plus the margin of the rule set.

.. note::

   A lens without vignetting or apertures lets the full pupil through at the edge of the
   field. The traced beam is then often larger than the real lens, and thin edges are
   reported that nobody would build. Set the vignetting or give the diameters.

Rule sets
---------

There is one file per process: ``polished_glass``, ``molded_glass``, ``molded_plastic``
and ``diamond_turned``. The material decides which one is used. Glass, mirrors and model
glasses get ``polished_glass``, so name the process if your model glass is a plastic:

.. code-block:: python

   check_dfm(optic, "molded_plastic")
   check_dfm(optic, {3: "molded_glass"})

To use the limits of your own shop, write a YAML file that extends a built-in one:

.. code-block:: yaml

   name: my_shop
   extends: polished_glass
   sources:
     my_shop: {organization: My Shop, title: Capability list, year: 2026}
   rules:
     center_thickness:
       prefer: {min: 2.0, source: my_shop}   # warning
       limit: {min: 1.0, source: my_shop}    # error
     shallow_sag:                            # empty: switch this rule off

.. code-block:: python

   check_dfm(optic, "my_shop.yaml")

Not covered
-----------

No published limits were found for thin film layers, gradient-index materials, or the
tolerances of molded glass. Test plate lists, stock lenses and prices are not included.
A thin resin layer on a glass lens (hybrid asphere) is treated as a cemented lens.

.. autosummary::
   :toctree: dfm/
   :caption: DFM Modules

   dfm
