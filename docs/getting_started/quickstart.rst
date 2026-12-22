Quickstart
==========

This page evaluates background distances, differentiates them with respect to
cosmological parameters, and computes a linear matter power spectrum with
:class:`~cosmograd.EisensteinHu`.

The examples assume 64-bit JAX. Set this before starting Python:

.. code-block:: console

   $ export JAX_ENABLE_X64=1

Background distances and gradients
----------------------------------

Start from :data:`~cosmograd.cosmologies.Planck18` (or construct
:class:`~cosmograd.FlatLCDM` explicitly):

.. code-block:: python

   import jax
   from cosmograd import FlatLCDM
   from cosmograd.cosmologies import Planck18

   cosmo = Planck18
   # Equivalently:
   # cosmo = FlatLCDM(H0=67.66, omega_m=0.31110, omega_b=0.04897,
   #                  n_s=0.9665, ln10as=3.047, n_eff=3.046)

   h_z = cosmo.hubble_parameter(1.0)             # 1/Mpc (c = 1)
   chi = cosmo.comoving_distance(1.0)            # Mpc
   d_l = cosmo.luminosity_distance(1.0)          # Mpc
   d_a = cosmo.angular_diameter_distance(1.0)    # Mpc
   z_inv = cosmo.redshift_at_comoving_distance(chi)  # 1.0

Because ``cosmo`` is a JAX pytree, differentiating with respect to it returns
an instance of the same class holding the partial derivatives with respect to
each parameter leaf:

.. code-block:: python

   grad = jax.grad(lambda c: c.luminosity_distance(1.0))(cosmo)
   grad.H0       # d(d_L) / d(H0)
   grad.omega_m  # d(d_L) / d(omega_m)

Cosmologies are immutable. Create a modified copy with
:meth:`~cosmograd.FlatLCDM.with_parameters`:

.. code-block:: python

   cosmo_alt = cosmo.with_parameters(omega_m=0.30, H0=70.0)

Matter power spectrum and linear growth
---------------------------------------

Wrap any background in :class:`~cosmograd.EisensteinHu` to compute the linear
matter power spectrum :math:`P(k, z)`, the normalised growth factor
:math:`D(z)`, and the logarithmic growth rate :math:`f(z)`:

.. code-block:: python

   import jax.numpy as jnp
   from cosmograd import EisensteinHu

   pert = EisensteinHu(cosmo)

   k = jnp.geomspace(1e-3, 1.0, 200)  # 1/Mpc
   z = jnp.array([0.0, 1.0, 2.0])

   # (k, z) broadcast elementwise -> shape (200, 3)
   pk = pert.matter_power_spectrum(k[:, None], z[None, :])  # Mpc^3
   d_z = pert.growth_function(z)
   f_z = pert.growth_rate(z)

.. plot::
   :caption: Top: comoving, luminosity, and angular-diameter distances for
             Planck 2018. Bottom: Eisenstein–Hu linear matter power spectra
             at redshifts 0, 1, and 2.
   :alt: Two stacked panels showing cosmological distances versus redshift
         and Eisenstein-Hu linear matter power spectra versus wavenumber.

   import jax
   import jax.numpy as jnp
   import matplotlib.pyplot as plt
   import numpy as np

   from cosmograd import EisensteinHu
   from cosmograd.cosmologies import Planck18

   jax.config.update("jax_enable_x64", True)

   cosmo = Planck18
   pert = EisensteinHu(cosmo)

   z_grid = np.linspace(0.0, 5.0, 200)
   chi = np.asarray(cosmo.comoving_distance(z_grid))
   d_l = np.asarray(cosmo.luminosity_distance(z_grid))
   d_a = np.asarray(cosmo.angular_diameter_distance(z_grid))

   k = jnp.geomspace(1e-3, 1.0, 300)
   zs = jnp.array([0.0, 1.0, 2.0])
   pk = np.asarray(pert.matter_power_spectrum(k[:, None], zs[None, :]))
   k_np = np.asarray(k)

   fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.5, 6.2))

   top.plot(z_grid, chi, label=r"$\chi(z)$")
   top.plot(z_grid, d_l, label=r"$d_L(z)$")
   top.plot(z_grid, d_a, label=r"$d_A(z)$")
   top.set_xlabel("$z$")
   top.set_ylabel("distance [Mpc]")
   top.legend()
   top.grid(alpha=0.3)

   for idx, zv in enumerate(np.asarray(zs)):
       bottom.loglog(k_np, pk[:, idx], label=f"$z = {zv:g}$")
   bottom.set_xlabel(r"$k\;[\mathrm{Mpc}^{-1}]$")
   bottom.set_ylabel(r"$P(k, z)\;[\mathrm{Mpc}^{3}]$")
   bottom.legend()
   bottom.grid(True, which="both", alpha=0.3)

   fig.tight_layout()

Custom expansion histories
--------------------------

If your parameters live in a dictionary, named tuple, or custom dataclass,
wrap your Hubble rate with :class:`~cosmograd.GenericBackground`. Define the
callables at module level so :func:`jax.jit` does not recompile for each new
instance:

.. code-block:: python

   import jax
   import jax.numpy as jnp
   from cosmograd import GenericBackground


   def hubble(p, z):
       e2 = p["omega_m"] * (1 + z) ** 3 + 1 - p["omega_m"]
       return p["h"] / 2997.92458 * jnp.sqrt(e2)


   def omega_m(p):
       return p["omega_m"]


   bg = GenericBackground({"h": 0.6736, "omega_m": 0.3153}, hubble, omega_m)
   grad = jax.grad(lambda b: b.luminosity_distance(1.0))(bg).params

``grad`` is a dictionary with the same keys as ``bg.params``.

Next steps
----------

- :doc:`/user_guide/concepts` explains the protocol contract, units, and
  parameter defaults.
- :doc:`/user_guide/backgrounds` covers curved models, numerical quadrature,
  and custom expansion histories.
- :doc:`/user_guide/perturbations` compares the growth solver,
  Eisenstein–Hu, CosmoPower-JAX, and baccoemu backends.
- :doc:`/user_guide/tutorial` builds a differentiable Fisher forecast.
