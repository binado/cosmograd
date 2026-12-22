Perturbations and power spectra
===============================

``cosmograd`` provides a Diffrax linear-growth ODE solver, an analytic
Eisenstein–Hu transfer and power spectrum implementation, and two optional
neural-emulator backends behind the :class:`~cosmograd.Perturbations`
protocol.

Linear growth ODE
-----------------

:func:`~cosmograd.perturbations.growth.linear_growth` solves the subhorizon
linear growth equation for pressureless clustering matter in GR on any
supplied :class:`~cosmograd.Background`:

.. math::

   D'' + \bigl(2 + (\ln H)'\bigr) D' - \tfrac{3}{2}\Omega_m(a) D = 0,

where primes denote derivatives with respect to :math:`x = \ln a`. Multiplying
by :math:`a^2 E(a)` puts the equation in Sturm–Liouville form without
derivatives of :math:`H`:

.. math::

   \bigl(a^2 E\, D'\bigr)' = \tfrac{3}{2} a^2 E\, \Omega_m(a) D.

Factoring out the matter-era behaviour :math:`D \propto a` and
:math:`E \propto a^{-3/2}` yields the dimensionless state
:math:`g = D / a`, :math:`u = a^{1/2} E\, D'`, evolved from
:math:`\ln a_\mathrm{initial}` to :math:`\ln a = 0` with Diffrax ``Tsit5``,
an adaptive ``PIDController``, dense output, and ``DirectAdjoint`` (which
supports both forward- and reverse-mode differentiation):

.. math::

   g' = \frac{u}{a^{3/2} E(a)} - g,
   \qquad
   u' = \tfrac{3}{2}\bigl(a^{3/2} E(a)\Omega_m(a) g - u\bigr).

Two initial-condition choices are supported:

- ``initial="matter"`` (default): sets :math:`D(a_i) = a_i` and
  :math:`f(a_i) = 1`. Requires negligible radiation, curvature, and dark
  energy at ``a_initial``. The default ``a_initial=1e-3`` is appropriate only
  without radiation (``t_cmb=0``); when radiation is present, pass
  :func:`~cosmograd.perturbations.growth.matter_domination_scale_factor` to
  pick the scale factor that maximises :math:`\Omega_m(a)`.
- ``initial="meszaros"``: starts from the matter+radiation growing mode
  :math:`D \propto 1 + \tfrac{3}{2}\Omega_m/\Omega_r`,
  :math:`f = 3\Omega_m / (2 + \Omega_m)`. With ``a_initial=1e-5``, it covers
  redshifts up to :math:`z \approx 10^5`. Keep ``a_initial >= 1e-8`` in
  float64 and ``>= 1e-6`` in float32.

For a Planck-like flat :math:`\Lambda\mathrm{CDM}` cosmology with
``initial="meszaros"``, :math:`[D(z)/D(5)]^2` differs from the CAMB linear
power ratio by less than 0.05 per cent for :math:`k \in [0.1, 1]\,\mathrm{Mpc}^{-1}`
and below 0.8 per cent at :math:`k = 0.01\,\mathrm{Mpc}^{-1}` for
:math:`z \le 100`; at :math:`z = 200` the differences are 0.2 per cent and
3 per cent; at :math:`z = 1000` they reach 5–7 per cent and 84 per cent.
Treat :math:`z \lesssim 200` as accurate and up to :math:`z \approx 1000` as
indicative.

.. plot::
   :caption: Top: normalised linear growth factor D(z) / D(0). Bottom:
             logarithmic growth rate f(z) = d ln D / d ln a, computed with
             linear_growth and initial="meszaros".
   :alt: Two stacked panels comparing D(z) and f(z) for Planck 2018, a CPL
         dark energy model, and an Einstein-de Sitter universe.

   import jax
   import matplotlib.pyplot as plt
   import numpy as np

   from cosmograd import FlatLCDM, FlatW0WaCDM
   from cosmograd.cosmologies import Planck18
   from cosmograd.perturbations.growth import linear_growth

   jax.config.update("jax_enable_x64", True)

   z = np.linspace(0.0, 4.0, 200)
   models = [
       ("Planck 2018", Planck18),
       (r"CPL ($w_0=-0.8,\,w_a=-0.4$)",
        FlatW0WaCDM(H0=67.66, omega_m=0.3111, omega_b=0.04897, w0=-0.8, wa=-0.4)),
       (r"EdS ($\Omega_m=1,\,T_\mathrm{CMB}=0$)",
        FlatLCDM(H0=67.66, omega_m=1.0, t_cmb=0.0)),
   ]

   fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.5, 5.6), sharex=True)
   for label, cosmo in models:
       initial = "matter" if cosmo.t_cmb == 0.0 else "meszaros"
       a_init = 1e-3 if cosmo.t_cmb == 0.0 else 1e-5
       d, f = linear_growth(cosmo, z, a_initial=a_init, initial=initial)
       top.plot(z, np.asarray(d), label=label)
       bottom.plot(z, np.asarray(f), label=label)

   top.set_ylabel(r"$D(z) / D(0)$")
   top.legend()
   top.grid(alpha=0.3)
   bottom.set_xlabel("$z$")
   bottom.set_ylabel(r"$f(z)$")
   bottom.grid(alpha=0.3)
   fig.tight_layout()

Analytic power spectra: ``EisensteinHu``
----------------------------------------

:class:`~cosmograd.EisensteinHu` combines the Eisenstein & Hu (1998) matter
transfer function :math:`T(k)` (with baryon acoustic oscillations and Silk
damping) with the matter-era-normalised growth factor :math:`D_\mathrm{md}`
from :func:`~cosmograd.perturbations.growth.linear_growth`
(``initial="meszaros"``, default ``a_initial=1e-5``):

.. math::

   P(k, z) = \frac{2\pi^2}{k^3}\,\mathcal{P}_\mathcal{R}(k)
   \left[\frac{2 (k^2 - 3K)\, T(k)\, D_\mathrm{md}(z)}{5\,\Omega_m H_0^2}\right]^2,

where :math:`H_0` is in :math:`\mathrm{Mpc}^{-1}` and the regular Mészáros
mode is normalised to :math:`D_\mathrm{md} = a + \tfrac{2}{3} a_\mathrm{eq}`
before integration so that the coefficient of :math:`a` is unity in matter
domination. The primordial spectrum is
:math:`\mathcal{P}_\mathcal{R}(k) = 10^{-10}\exp(\mathrm{ln10as})\,(k / 0.05\,\mathrm{Mpc}^{-1})^{n_s - 1}`.

Using ``EisensteinHu`` with a custom background requires a module-level
``parameters`` callable returning
:class:`~cosmograd.perturbations.eisenstein_hu.EisensteinHuParameters`:

.. code-block:: python

   from cosmograd import EisensteinHu
   from cosmograd.perturbations.eisenstein_hu import EisensteinHuParameters


   def eh_params(bg):
       return EisensteinHuParameters(
           omega_b=bg.params["omega_b"],
           n_s=bg.params["n_s"],
           ln10as=bg.params["ln10as"],
           t_cmb=2.7255,
       )


   pert = EisensteinHu(bg, parameters=eh_params)

Caveats:

- Linear power only: passing ``nonlinear=True`` raises
  ``NotImplementedError``.
- Curvature is supported to first order at flatness via :math:`k^2 - 3K`,
  keeping the early transfer shape fixed at fixed Laplacian :math:`k`.
- Massive neutrinos are not modelled.

.. plot::
   :caption: Eisenstein–Hu linear matter power spectrum at z = 0 for varying
             baryon fraction omega_b / omega_m at fixed omega_m and H0.
             Higher baryon fractions amplify the acoustic oscillations and
             suppress small-scale power through Silk damping.
   :alt: Log-log plot of Eisenstein-Hu linear matter power spectra at z = 0
         for three baryon densities showing BAO wiggles and damping.

   import jax
   import jax.numpy as jnp
   import matplotlib.pyplot as plt
   import numpy as np

   from cosmograd import EisensteinHu
   from cosmograd.cosmologies import Planck18

   jax.config.update("jax_enable_x64", True)

   k = jnp.geomspace(1e-3, 1.0, 400)
   fig, ax = plt.subplots(figsize=(6.5, 4.0))
   for ob, label in [(0.02, r"$\Omega_b = 0.02$"),
                     (0.04897, r"$\Omega_b = 0.049$ (Planck 2018)"),
                     (0.10, r"$\Omega_b = 0.10$")]:
       cosmo = Planck18.with_parameters(omega_b=ob)
       pk = np.asarray(EisensteinHu(cosmo).matter_power_spectrum(k, 0.0))
       ax.loglog(np.asarray(k), pk, label=label)

   ax.set_xlabel(r"$k\;[\mathrm{Mpc}^{-1}]$")
   ax.set_ylabel(r"$P(k, z=0)\;[\mathrm{Mpc}^{3}]$")
   ax.legend()
   ax.grid(True, which="both", alpha=0.3)
   fig.tight_layout()

CosmoPower-JAX backend
----------------------

Install the extra with ``uv add 'cosmograd[cosmopower]'`` and import
:class:`~cosmograd.perturbations.cosmopower.CosmoPower` explicitly:

.. code-block:: python

   from cosmograd.cosmologies import Planck18
   from cosmograd.perturbations.cosmopower import CosmoPower

   lin = CosmoPower(Planck18)
   nl = CosmoPower(Planck18, nonlinear=True, c_min=3.13, eta_0=0.603)

``CosmoPower`` wraps the ``mpk_lin`` linear network and optional ``mpk_boost``
HMcode nonlinear boost of Spurio Mancini et al. (2022) and Piras & Spurio
Mancini (2023). Both are interpolated linearly in :math:`\ln k` and
:math:`\ln P` on a fixed grid covering
:math:`10^{-5} \le k \le 9.8\,\mathrm{Mpc}^{-1}` (attributes ``k_min`` and
``k_max``). Weights are loaded on first use, cached outside the pytree, and
never become pytree leaves.

- **Expansion history**: flat :math:`\Lambda\mathrm{CDM}` with massless
  neutrinos.
- **Training parameter box** (not checked at runtime):
  :math:`\Omega_b h^2 \in [0.01875, 0.02625]`,
  :math:`(\Omega_m - \Omega_b) h^2 \in [0.05, 0.255]`,
  :math:`h \in [0.64, 0.82]`, :math:`n_s \in [0.84, 1.1]`,
  :math:`\ln(10^{10} A_s) \in [1.61, 3.91]`,
  :math:`c_\mathrm{min} \in [2, 4]`, :math:`\eta_0 \in [0.5, 1]`, and
  :math:`0 \le z \le 5`.
- **High-redshift continuation**: above :math:`z = 5`, linear power and growth
  scale the :math:`z = 5` spectrum by :math:`[D(z) / D(5)]^2` using
  :func:`~cosmograd.perturbations.growth.linear_growth` with
  ``initial="meszaros"`` and ``a_initial=1e-5``. Nonlinear power
  (``nonlinear=True``) does not use this continuation and evaluates both
  emulators directly at ``z``.
- **Growth**: read directly from the linear spectrum,
  :math:`D(z, k) = \sqrt{P(k, z) / P(k, 0)}` and
  :math:`f = -\tfrac{1}{2}(1 + z)\,\partial_z \ln P(k, z)` by automatic
  differentiation. When ``k`` is ``None``, both are evaluated at ``k_growth``
  (default ``0.01`` 1/Mpc).
- **Wavenumber extrapolation**: by default, wavenumbers outside
  ``[k_min, k_max]`` are clamped to the nearest edge. Pass ``extrapolate=True``
  to continue the linear spectrum smoothly: constant transfer function
  :math:`P \propto k\,\mathcal{P}_\mathcal{R}(k)` below ``k_min``, and
  continuation of the log-log slope measured over
  ``[extrapolation_slope_fraction * k_max, k_max]`` above ``k_max``. The
  HMcode boost stays clamped to its grid.
- **Custom backgrounds**: pass a module-level ``parameters`` callable
  returning
  :class:`~cosmograd.perturbations.cosmopower.CosmoPowerParameters`.

baccoemu backend
----------------

Install the extra with ``uv add 'cosmograd[bacco]'`` and import
:class:`~cosmograd.perturbations.baccoemu.BaccoEmu` explicitly:

.. code-block:: python

   from cosmograd.cosmologies import Planck18
   from cosmograd.perturbations.baccoemu import BaccoEmu

   lin = BaccoEmu(Planck18)
   nl = BaccoEmu(Planck18, nonlinear=True, model_name="Arico2023")
   nl.check_bounds(k=0.1, z=0.5)

``BaccoEmu`` is a differentiable JAX port of ``baccoemu.Matter_powerspectrum``
with no-wiggles BAO smearing and no baryonic boost. It supports flat
:math:`w_0 w_a\mathrm{CDM}` cosmologies with massive neutrinos
(``neutrino_mass`` in eV, with :math:`\Omega_\nu h^2 = M_\nu / 93.14`),
total or cold matter (``cold=True``), and amplitude set by either ``ln10as``
or ``sigma8_cold``.

- **Nonlinear models**: ``model_name="Angulo2021"`` (default;
  :math:`k \le 4.9\,h\,\mathrm{Mpc}^{-1}`, :math:`z \le 1.5`) or
  ``model_name="Arico2023"`` (:math:`k \le 9.8\,h\,\mathrm{Mpc}^{-1}`,
  :math:`z \le 2.6`). Linear networks cover
  :math:`10^{-4} \le k / (h\,\mathrm{Mpc}^{-1}) \le 50` and :math:`z \le 9`.
- **Precision and interpolation**: the native ``baccoemu`` networks evaluate
  in float32. Outputs are interpolated with a cubic spline in :math:`\ln k`.
- **Growth**: :meth:`~cosmograd.perturbations.baccoemu.BaccoEmu.growth_rate`
  uses a 5-point least-squares finite-difference slope in :math:`\ln a` over
  :math:`|\Delta \ln a| \le 0.06` to smooth over the piecewise-linear ReLU
  networks.
- **Extrapolation**: pass ``extrapolate=True`` to apply the same constant
  transfer / log-log slope policy outside ``[k_min, k_max]`` to the linear
  spectrum (and growth at an explicit ``k``).
- **Bounds checking**: call
  :meth:`~cosmograd.perturbations.baccoemu.BaccoEmu.check_bounds` outside
  traced code to validate cosmology parameters, ``k``, and ``z`` eagerly.
- **Weight caching**: archives are downloaded once into your user cache
  directory (via ``platformdirs``), verified against pinned SHA-256 digests,
  and symlinked into ``baccoemu``'s install directory.
- **Custom backgrounds**: pass a module-level ``parameters`` callable
  returning
  :class:`~cosmograd.perturbations.baccoemu.BaccoEmuParameters`.

Choosing a backend
------------------

.. list-table::
   :header-rows: 1

   * - Backend
     - Expansion history
     - Nonlinear
     - Massive :math:`\nu`
     - Trusted :math:`k` / :math:`z` range
     - Extra
   * - :class:`~cosmograd.EisensteinHu`
     - Any (1st-order curvature)
     - No
     - No
     - Subhorizon late-time
     - built in
   * - :class:`~cosmograd.perturbations.cosmopower.CosmoPower`
     - Flat :math:`\Lambda\mathrm{CDM}`
     - HMcode
     - No
     - :math:`10^{-5}`–:math:`9.8\,\mathrm{Mpc}^{-1}`, :math:`z \le 5`
       (growth cont. above)
     - ``cosmopower``
   * - :class:`~cosmograd.perturbations.baccoemu.BaccoEmu`
     - Flat :math:`w_0 w_a\mathrm{CDM}`
     - Yes
     - Yes
     - :math:`10^{-4}`–:math:`50\,h\,\mathrm{Mpc}^{-1}`, :math:`z \le 9`
       (lin); narrower for nl
     - ``bacco``
