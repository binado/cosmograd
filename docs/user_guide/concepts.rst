Design and conventions
======================

``cosmograd`` separates *what a cosmology computes* from *which parameters it
holds*. Downstream libraries depend only on two small protocols, so native
models, custom Hubble rates, analytic spectra, and neural emulators are
interchangeable.

The two protocols
-----------------

Both protocols are :func:`typing.runtime_checkable` and specify behaviour
only. Consumers should never inspect model-specific attributes such as
``cosmo.h`` or ``cosmo.omega_m``.

:class:`~cosmograd.Background`
   Homogeneous expansion history and distances. An implementation provides:

   - :attr:`~cosmograd.Background.hubble_constant`
   - :meth:`~cosmograd.Background.hubble_parameter`
   - :meth:`~cosmograd.Background.matter_density_parameter`
   - :meth:`~cosmograd.Background.comoving_distance`
   - :meth:`~cosmograd.Background.redshift_at_comoving_distance`

   Curved models additionally override
   :attr:`~cosmograd.Background.spatial_curvature` (which defaults to zero)
   and :meth:`~cosmograd.Background.transverse_comoving_distance` (which
   defaults to :meth:`~cosmograd.Background.comoving_distance`). Subclasses
   that inherit from ``Background`` automatically gain
   :meth:`~cosmograd.Background.luminosity_distance`,
   :meth:`~cosmograd.Background.angular_diameter_distance`, and
   :meth:`~cosmograd.Background.differential_comoving_volume`, all routed
   through :meth:`~cosmograd.Background.transverse_comoving_distance`.

:class:`~cosmograd.Perturbations`
   Linear growth and matter power spectra paired with a
   :attr:`~cosmograd.Perturbations.background`:

   - :meth:`~cosmograd.Perturbations.growth_function`
   - :meth:`~cosmograd.Perturbations.growth_rate`
   - :meth:`~cosmograd.Perturbations.matter_power_spectrum`
   - :meth:`~cosmograd.Perturbations.linear_matter_power_spectrum`
   - :meth:`~cosmograd.Perturbations.primordial_power_spectrum`

   The paired :attr:`~cosmograd.Perturbations.background` need not reproduce
   the exact expansion history used inside an emulator; each backend
   documents how the two relate.

Units and conventions
---------------------

Every implementation shares the following conventions:

.. list-table::
   :header-rows: 1

   * - Quantity
     - Unit / convention
   * - Distances (:math:`\chi`, :math:`D_M`, :math:`d_L`, :math:`d_A`)
     - :math:`\mathrm{Mpc}` (never :math:`h^{-1}\,\mathrm{Mpc}`)
   * - Wavenumber :math:`k`
     - :math:`\mathrm{Mpc}^{-1}` (never :math:`h\,\mathrm{Mpc}^{-1}`)
   * - Hubble rate :math:`H(z)` and :math:`H_0` property
     - :math:`\mathrm{Mpc}^{-1}` (:math:`c = 1`)
   * - ``H0`` constructor argument
     - :math:`\mathrm{km\,s^{-1}\,Mpc^{-1}}`, divided by
       :data:`~cosmograd.constants.C_KM_S` (:math:`299792.458`)
   * - Spatial curvature :math:`K = -\Omega_k H_0^2`
     - :math:`\mathrm{Mpc}^{-2}`, positive for closed universes
       (:math:`\Omega_k > 0` is open)
   * - Matter power spectrum :math:`P(k, z)`
     - :math:`\mathrm{Mpc}^3`
   * - Primordial power spectrum :math:`\mathcal{P}_\mathcal{R}(k)`
     - Dimensionless, :math:`A_s (k / k_*)^{n_s - 1}` with
       :math:`k_* = 0.05\,\mathrm{Mpc}^{-1}` and
       :math:`A_s = 10^{-10}\exp(\mathrm{ln10as})`
   * - Positional argument order
     - ``(k, z)`` whenever both are positional
   * - Shapes and batching
     - One cosmology per object; ``k`` and ``z`` broadcast elementwise.
       Batch over cosmologies with :func:`jax.vmap`.

Pytree layout and parameter defaults
------------------------------------

Every cosmology must be a JAX pytree whose only leaves are its cosmological
parameters. A :class:`typing.Protocol` cannot enforce this, so each
implementation upholds it.

The four native background classes (:class:`~cosmograd.FlatLCDM`,
:class:`~cosmograd.LCDM`, :class:`~cosmograd.FlatW0WaCDM`,
:class:`~cosmograd.W0WaCDM`) are frozen dataclasses registered as pytrees:

- **Differentiable leaves**: ``H0``, ``omega_m``, ``omega_k`` (curved models),
  ``w0`` and ``wa`` (CPL models), ``omega_b``, ``n_s``, and ``ln10as``.
- **Static metadata**: ``t_cmb`` and ``n_eff``.

``omega_b``, ``n_s``, and ``ln10as`` are read only by perturbation backends;
no background method uses them. They are still pytree leaves on every native
cosmology and default to the Planck 2018 values of
:data:`~cosmograd.cosmologies.Planck18`.

.. warning::

   If you construct a background without setting ``omega_b``, ``n_s``, or
   ``ln10as`` and pass it to a perturbation backend, those defaults are used
   without warning. The default ``omega_b`` does **not** rescale with ``H0``;
   set it explicitly whenever you want to hold :math:`\Omega_b h^2` fixed.

Standard cosmologies
--------------------

:mod:`cosmograd.cosmologies` provides ready-made :class:`~cosmograd.FlatLCDM`
instances mirroring :mod:`astropy.cosmology.realizations`:

- :data:`~cosmograd.cosmologies.Planck13`
- :data:`~cosmograd.cosmologies.Planck15`
- :data:`~cosmograd.cosmologies.Planck18`
- :data:`~cosmograd.cosmologies.available` (read-only mapping by name)

Their parameters are stored as Python floats, so importing
:mod:`cosmograd.cosmologies` does not initialise JAX and their runtime
precision follows ``jax_enable_x64``.

Because ``cosmograd`` does not include massive neutrinos in its native
backgrounds, ``omega_m`` is the total non-relativistic density quoted in the
Planck papers—corresponding to astropy's ``Om0 + Onu0``. Comoving distances
agree with astropy to about :math:`5 \times 10^{-5}` for :math:`z \le 3`.

No runtime input validation
---------------------------

Traced methods do not validate that redshifts are non-negative, wavenumbers
are positive, or parameters lie inside an emulator's training box. Input
checks convert JAX arrays to Python booleans and break ``jax.jit``,
``jax.vmap``, and ``jax.grad``. Valid ranges are documented in each class
and method docstring. Where eager validation is needed for an emulator box,
call :meth:`~cosmograd.perturbations.baccoemu.BaccoEmu.check_bounds` outside
traced code.
