Background models
=================

``cosmograd`` provides four native background classes covering flat and
curved :math:`\Lambda\mathrm{CDM}` and CPL dark energy, a
:class:`~cosmograd.GenericBackground` wrapper for custom expansion histories,
and the underlying pure functions in :mod:`cosmograd.background.functional`.

Native CPL and ΛCDM models
--------------------------

All four native backgrounds share the same dimensionless expansion rate with
matter, radiation, curvature, and Chevallier–Polarski–Linder (CPL) dark
energy, :math:`w(a) = w_0 + w_a (1 - a)`:

.. math::

   E^2(z) = \Omega_m (1 + z)^3 + \Omega_r (1 + z)^4
   + \Omega_k (1 + z)^2
   + \Omega_\mathrm{de} (1 + z)^{3(1 + w_0 + w_a)}
   \exp\!\left(-\frac{3 w_a z}{1 + z}\right),

where :math:`\Omega_\mathrm{de} = 1 - \Omega_m - \Omega_r - \Omega_k`. The
present-day radiation density combines photons and ``n_eff`` massless
neutrino species:

.. math::

   \Omega_\gamma h^2 = \Omega_{\gamma,\mathrm{fid}} h^2
   \left(\frac{T_\mathrm{CMB}}{2.7255\,\mathrm{K}}\right)^4,
   \qquad
   \Omega_r = \Omega_\gamma \left[1 + \frac{7}{8}\left(\frac{4}{11}\right)^{4/3} N_\mathrm{eff}\right],

with :math:`\Omega_{\gamma,\mathrm{fid}} h^2 = 2.4729753 \times 10^{-5}`
(:data:`~cosmograd.constants.OMEGA_GAMMA_H2_FIDUCIAL`).

.. list-table::
   :header-rows: 1

   * - Class
     - Free background leaves
     - Fixed parameters
   * - :class:`~cosmograd.FlatLCDM`
     - ``H0``, ``omega_m``
     - :math:`\Omega_k = 0`, :math:`w_0 = -1`, :math:`w_a = 0`
   * - :class:`~cosmograd.LCDM`
     - ``H0``, ``omega_m``, ``omega_k``
     - :math:`w_0 = -1`, :math:`w_a = 0`
   * - :class:`~cosmograd.FlatW0WaCDM`
     - ``H0``, ``omega_m``, ``w0``, ``wa``
     - :math:`\Omega_k = 0`
   * - :class:`~cosmograd.W0WaCDM`
     - ``H0``, ``omega_m``, ``omega_k``, ``w0``, ``wa``
     - none

All four also carry ``omega_b``, ``n_s``, and ``ln10as`` as pytree leaves
(for perturbation backends) and ``t_cmb`` and ``n_eff`` as static metadata.
Every native class provides ``with_parameters(...)``, which returns a new
instance with only the requested fields replaced; parameters fixed by the
model are absent from its signature, so passing them is caught by static type
checkers:

.. code-block:: python

   from cosmograd import W0WaCDM

   cosmo = W0WaCDM(H0=67.66, omega_m=0.3111, omega_k=0.0, w0=-0.9, wa=0.1)
   updated = cosmo.with_parameters(w0=-1.0, wa=0.0)

Spatial curvature and transverse distances
------------------------------------------

The spatial curvature is :math:`K = -\Omega_k H_0^2` in
:math:`\mathrm{Mpc}^{-2}` (:math:`K > 0` for closed models,
:math:`\Omega_k > 0` for open models). Given a line-of-sight comoving distance
:math:`\chi`, the transverse comoving distance is

.. math::

   D_M = \chi\,\mathrm{sinhc}\!\left(\sqrt{-K\chi^2}\right)
       = \chi\,\mathrm{sinhc}\!\left(\sqrt{\Omega_k (H_0 \chi)^2}\right),

using :math:`\sin(\sqrt{-x})/\sqrt{-x}` when :math:`x < 0`. For
:math:`|x| < 10^{-2}`, ``cosmograd`` evaluates the Taylor series
:math:`1 + x/6 + x^2/120 + x^3/5040` instead of the closed form, avoiding
division by zero and keeping values and derivatives smooth through
:math:`\Omega_k = 0`.

Native backgrounds and :class:`~cosmograd.GenericBackground` also expose
``transverse_comoving_distance_from_chi(chi)`` for converting a precomputed
radial distance grid directly.

.. plot::
   :caption: Top: transverse comoving distance D_M(z) for open, flat, and
             closed LCDM cosmologies. Bottom: exact derivative of D_M(z = 2)
             with respect to omega_k across flatness, computed with jax.grad.
   :alt: Two stacked panels showing transverse comoving distance versus
         redshift for three curvatures, and its derivative with respect to
         omega_k smoothly crossing zero.

   import jax
   import jax.numpy as jnp
   import matplotlib.pyplot as plt
   import numpy as np

   from cosmograd import LCDM

   jax.config.update("jax_enable_x64", True)

   z = np.linspace(0.0, 4.0, 200)
   fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.5, 5.8))

   for omk, label in [(0.1, r"open ($\Omega_k = +0.1$)"),
                      (0.0, r"flat ($\Omega_k = 0$)"),
                      (-0.1, r"closed ($\Omega_k = -0.1$)")]:
       cosmo = LCDM(H0=67.66, omega_m=0.3111, omega_k=omk)
       top.plot(z, np.asarray(cosmo.transverse_comoving_distance(z)), label=label)
   top.set_xlabel("$z$")
   top.set_ylabel(r"$D_M(z)$ [Mpc]")
   top.legend()
   top.grid(alpha=0.3)

   def dm_at_z2(omk):
       return LCDM(H0=67.66, omega_m=0.3111, omega_k=omk).transverse_comoving_distance(2.0)

   omk_grid = jnp.linspace(-0.05, 0.05, 201)
   deriv = np.asarray(jax.vmap(jax.grad(dm_at_z2))(omk_grid))
   bottom.plot(np.asarray(omk_grid), deriv)
   bottom.axvline(0.0, color="0.5", ls="--", lw=0.8)
   bottom.set_xlabel(r"$\Omega_k$")
   bottom.set_ylabel(r"$\partial D_M(z=2)/\partial\Omega_k$ [Mpc]")
   bottom.grid(alpha=0.3)

   fig.tight_layout()

Numerical integration and inversion
-----------------------------------

- :meth:`~cosmograd.Background.comoving_distance` evaluates
  :math:`\chi(z) = \int_0^z \mathrm{d}z' / H(z')` with a 32-point
  Gauss–Legendre rule in :math:`x = \ln(1 + z)`. Nodes and weights are built
  once at compile time via ``jax.ensure_compile_time_eval()``.
- :meth:`~cosmograd.Background.redshift_at_comoving_distance` solves
  :math:`\chi(z) = \chi_\mathrm{target}` using 7 fixed Newton iterations in
  :math:`\ln(1 + z)`, starting from the low-redshift limit :math:`H_0 \chi`.
  It wraps the solver in :func:`jax.lax.custom_root` with a custom JVP on the
  residual, so derivatives come from the implicit function theorem rather
  than differentiating through the loop iterations.

Custom backgrounds with ``GenericBackground``
---------------------------------------------

:class:`~cosmograd.GenericBackground` adapts any caller-owned parameter
pytree (a dictionary, named tuple, or registered dataclass) and a Hubble rate
callable into a full :class:`~cosmograd.Background` object. Gradients and
batches come back in your own parameter layout:

.. code-block:: python

   import jax
   import jax.numpy as jnp
   from cosmograd import GenericBackground


   def hubble(p, z):
       e2 = p["omega_m"] * (1 + z) ** 3 + p["omega_k"] * (1 + z) ** 2 + (
           1 - p["omega_m"] - p["omega_k"]
       )
       return p["h"] / 2997.92458 * jnp.sqrt(e2)


   def omega_m(p):
       return p["omega_m"]


   def omega_k(p):
       return p["omega_k"]


   params = {"h": 0.6766, "omega_m": 0.3111, "omega_k": 0.0}
   bg = GenericBackground(params, hubble, omega_m, omega_k=omega_k)
   grad = jax.grad(lambda b: b.luminosity_distance(1.0))(bg).params

Omit ``omega_k`` (or pass ``None``) for a flat universe.

.. note::

   The callables ``hubble``, ``omega_m``, and ``omega_k`` are static pytree
   metadata. JAX compares static metadata by identity, so define them once at
   module level. Passing an inline ``lambda`` inside the constructor makes
   every instance look different to :func:`jax.jit` and triggers
   recompilation.

Pure-function layer
-------------------

If you do not want a wrapper object, :mod:`cosmograd.background.functional`
exposes the same calculations as pure functions taking
``(hubble_parameter, params, ...)`` directly:

- :func:`~cosmograd.background.functional.matter_density_parameter`
- :func:`~cosmograd.background.functional.comoving_distance`
- :func:`~cosmograd.background.functional.transverse_comoving_distance`
- :func:`~cosmograd.background.functional.redshift_at_comoving_distance`

The native backgrounds and :class:`~cosmograd.GenericBackground` are thin
bindings around these functions.
