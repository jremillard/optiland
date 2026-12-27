.. _nsq_limitations_and_roadmap:

NSQ Limitations & Roadmap
=========================

What the non-sequential (NSQ) engine can do today, what it cannot do yet, and
what is planned. See :ref:`nsq_validation_report` for what the engine
is actually checked against in CI (closed-form benchmarks and invariants).

Pre-release status
-------------------

NSQ is part of Optiland since v0.6.3, but it is still marked pre-release: its
API may change between versions without a deprecation cycle, unlike the rest of
Optiland. Pin your Optiland version if you build on it. Gradients are correct
for rays that keep hitting the same refractive and reflective surfaces;
**visibility gradients** are zero unless you give the edges a width (see
Limitations).

Capability envelope
--------------------

NSQ ships **two engines for two jobs**:

- **Forward mode (NumPy backend).** 1 × 10\ :sup:`7`\+ rays at ``max_depth`` 16,
  fully batched with live ray compaction and hard pixel binning. This is the
  production path for illumination and stray-light analysis, and the only
  backend that supports bounded ghost-path splitting.
- **Gradient mode (PyTorch backend).** ~1 × 10\ :sup:`5` rays at ``max_depth``
  16 on a single GPU. A full autograd graph is built through the Monte Carlo
  loop, so memory scales as ``O(num_rays × max_depth)`` (compaction is disabled
  to keep fixed tensor shapes). This is the path for optimization and ML layers.

Switch engines through ``optiland.backend``::

    import optiland.backend as be
    be.set_backend("torch")   # enables gradient mode

Physics coverage, as of this page:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Capability
     - Status
   * - Fresnel reflection/refraction
     - Differentiable, both backends.
   * - AR / thin-film coatings
     - Implemented via ``optiland.coatings``; NSQ and the
       sequential engine agree on R by construction.
   * - Mirror reflectance
     - Required, explicit (constant, wavelength-dependent, or coating). No
       implicit perfect-mirror default.
   * - Bulk (Beer-Lambert) absorption
     - Implemented, differentiable w.r.t. ``k`` and path length.
   * - Diffuse/scatter BSDFs
     - Lambertian (with a differentiable reflect/transmit split via
       ``transmissive_fraction``), Harvey-Shack, tabulated.
   * - Medium sidedness
     - Geometric (``n_geom``-based), correct for index-matched/cemented
       interfaces. ``Volume`` adds construction-time watertightness
       validation for compound components.
   * - Detectors
     - Unified intersection pass, ``absorb`` flag for transmissive
       (non-terminating) detectors, attached ``total_flux``, true
       differentiable Gaussian splat.
   * - Aspheric and freeform faces
     - Any sequential ``optiland.geometries`` shape through
       ``SequentialGeometryAdapter``, for example the B-spline sag in
       :doc:`caustic_freeform`.
   * - Ghost and stray-light analysis
     - Path filters on detectors (``optiland.nonsequential.paths``), ranked
       ghost paths and point source transmittance
       (``optiland.nonsequential.analysis``). See :doc:`ghost_analysis`.
   * - Measured sources
     - IES LM-63 photometric files via ``IESSource``.
   * - Rare-path sampling
     - Importance biasing (both backends), bounded splitting (NumPy only),
       unbiased Russian roulette.
   * - Reproducibility
     - Counter-based PCG32, bit-identical random decisions across
       ``batch_size``/compaction/backend (see the developer guide).
   * - Photometric units
     - Radiometric core (W) with a lumen/lux conversion layer
       (``optiland.nonsequential.units``).
   * - Diagnostics
     - Self-diagnosing ``SimulationResult.report()``: depth truncation,
       roulette loss, unreached geometry, per-detector undersampling.
   * - Volumetric scattering
     - Implemented with the Henyey-Greenstein phase function
       (``VolumeScatter``), differentiable w.r.t. the coefficient, the
       anisotropy and path length. See Limitations below.
   * - Polarization
     - Follows each ray's polarization through surfaces, thin films,
       polarizers, retarders and mirrors; Stokes parameters per ray in
       ``RayDatabase``. Scattered light leaves unpolarized.
   * - Visibility gradients
     - With ``SamplingPolicy.edge_width``, for the edges of stops, mirrors and
       other open surfaces. Zero otherwise (roadmap item 1). See Limitations
       below.

Limitations
------------

1. **Visibility gradients are zero by default.** This is the biggest physics gap. When a ray
   silhouette moves across a surface boundary (vignetting, occlusion,
   which-surface-hit), that boundary contributes **no** gradient. The
   detached-sample / attached-weight estimator differentiates interior
   interactions (Fresnel, refraction, dispersion, BSDF lobes, absorption)
   but not the discrete visibility decision. Reparameterization (roadmap #1)
   closes this gap. Until then, ``scene.sampling_policy =
   SamplingPolicy(edge_width=0.5)`` blurs the edges of stops, mirrors and other
   open surfaces over 0.5 mm, and the gradient of that blurred scene is right.
   Faces of a closed body, the outline of a curved body and the border of a
   detector keep sharp edges. Positions and tilts of components carry no
   gradient at all. A dedicated test
   (``tests/nonsequential/test_nsq_geometric_gradients.py``) explicitly
   asserts this behaviour.
2. **Mesh geometry is forward-only.** Analytic conics
   (:class:`~optiland.nonsequential.components.geometry.ConicGeometry`,
   :class:`~optiland.nonsequential.components.geometry.SphereGeometry`,
   :class:`~optiland.nonsequential.components.geometry.ParaboloidGeometry`) are
   differentiable; :class:`~optiland.nonsequential.components.geometry.MeshGeometry`
   is not: calling ``backward()`` through a mesh interaction will raise.
3. **Source geometry is not differentiable.** Source sampling
   (aperture position, emission angle, emitter extent) runs in NumPy, so
   ``aperture_radius``, ``half_angle_deg`` and the extended-source dimensions
   cannot carry gradients. Passing a ``requires_grad`` tensor for one of these
   raises :class:`NotImplementedError` rather than detaching silently, so a
   dead design variable is never mistaken for a live one. Source
   ``total_flux`` *is* differentiable. ``SpectralDetector`` extents are
   likewise detached (the detector accumulates into a NumPy histogram);
   :class:`~optiland.nonsequential.detectors.IrradianceDetector` extents and
   ``total_flux`` are differentiable.
4. **Polarization is off by default.** Without it, surfaces average s and p
   (see :ref:`nsq_coatings`). Scattering does not preserve any polarization,
   and the detectors other than ``RayDatabaseDetector`` give no Stokes
   parameters.
5. **Volumetric scattering is not in path signatures.** A trace with
   ``paths`` or a detector ``path_filter`` raises when a medium scatters in its
   bulk. The coefficient and the anisotropy do not depend on wavelength.
6. **Gradient-mode memory cap.** The ~1 × 10\ :sup:`5`-ray envelope is a hard
   constraint of the default autograd strategy.
   ``scene.trace(..., backend=TorchBackend(gradient_mode="replay"))`` lifts it:
   memory then depends on ``batch_size`` and depth, not on the number of rays. The separate package
   `optiland-drjit <https://github.com/optiland/optiland-drjit>`_ already works
   this way for the scenes and parameters that it supports.
7. **Cost of very many surfaces.** A tree of bounding spheres finds the
   surfaces near a ray, and with the NumPy backend each interaction works on
   the rays that hit the surface. The time still grows with the number of
   *different* surfaces that light hits, because each is evaluated separately,
   and PyTorch evaluates every hit surface for the whole bundle. Meshes and
   custom shapes are tested against every ray. ``benchmarks/nonsequential/``
   measures this (roadmap #7).

Roadmap
-------

Ordered by priority. Each item names the seam or reference paper.

1. **Reparameterization for visibility gradients**: warped-area
   reparameterization (Loubet et al. 2019; Bangaru et al. 2020) so
   silhouette / vignetting / which-surface-hit gradients become correct for
   every edge and without blur. ``edge_width`` covers open surfaces today.
2. **Optimization integration**: NSQ scenes have their own torch-based
   optimization loop (``NSQOptimizationProblem``, used in :doc:`caustic_freeform`).
   ``ParametricScene`` connects a scene to the ``Variable`` / operand system and
   the optimizers of the sequential engine.
3. **Path Replay Backpropagation (PRB)**: ``gradient_mode="replay"`` already
   makes gradient memory independent of the number of rays. Still open is
   memory that does not grow with the depth either (Vicini et al. 2021).
4. **GUI integration**: NSQ scene building and visualization in ``optiland_gui``.
5. **Volumetric scattering**: done, see the status table. Path signatures and
   wavelength-dependent coefficients are still open.
6. **Polarization**: done, apart from scattering that preserves polarization
   and Stokes maps.
7. **Interactions across surfaces**: evaluate all surfaces of one kind in one
   call, as the intersections already are, and do so on PyTorch too.
8. **Mitsuba 3 / OptiX backend**: a further high-performance
   :class:`~optiland.nonsequential.backends.base.TracerBackend` plugin
   consuming the same ``SceneIR`` the reference backends interpret. A Dr.Jit
   backend for GPU and CPU exists as the separate package
   `optiland-drjit <https://github.com/optiland/optiland-drjit>`_.

Get involved
------------

**Try it and tell us what you build.** If you use NSQ for illumination design,
stray-light analysis, or differentiable optics, open a
`GitHub issue <https://github.com/optiland/optiland/issues>`_ and describe
your use case. Your feedback directly shapes the roadmap.

**Contribute.** The roadmap items above (especially reparameterization, PRB, and
GUI integration) are open for contributors. Development happens on ``master``;
PRs target ``master`` directly. The canonical engine reference is the
:doc:`developer guide </developers_guide/nonsequential_raytracing>`.

References
----------

- Loubet, Holzschuch & Jakob, *Reparameterizing Discontinuous Integrands for
  Differentiable Rendering*, SIGGRAPH Asia 2019.
- Bangaru, Li & Durand, *Unbiased Warped-Area Sampling for Differentiable
  Rendering*, SIGGRAPH Asia 2020.
- Vicini, Speierer & Jakob, *Path Replay Backpropagation of Light Paths*,
  SIGGRAPH 2021.
