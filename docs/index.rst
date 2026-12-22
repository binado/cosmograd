cosmograd
=========

``cosmograd`` provides differentiable cosmology in JAX behind two small
protocol contracts: :class:`~cosmograd.Background` for homogeneous expansion
histories and distances, and :class:`~cosmograd.Perturbations` for linear
growth and matter power spectra.

Every cosmology is a JAX pytree whose leaves are its cosmological parameters.
Functions over backgrounds and perturbations compose with ``jax.jit``,
``jax.vmap``, and ``jax.grad``, so parameter derivatives, Fisher matrices, and
gradient-based inference come directly from automatic differentiation.

The package includes:

- Native flat and curved :math:`\Lambda\mathrm{CDM}` and
  :math:`w_0 w_a\mathrm{CDM}` backgrounds with radiation
  (:class:`~cosmograd.FlatLCDM`, :class:`~cosmograd.LCDM`,
  :class:`~cosmograd.FlatW0WaCDM`, :class:`~cosmograd.W0WaCDM`).
- :class:`~cosmograd.GenericBackground` for wrapping a Hubble rate over any
  caller-owned parameter pytree.
- A Diffrax linear-growth ODE solver
  (:func:`~cosmograd.perturbations.growth.linear_growth`) and analytic
  Eisenstein–Hu matter power spectra (:class:`~cosmograd.EisensteinHu`).
- Optional CosmoPower-JAX and bacco emulator backends
  (:class:`~cosmograd.perturbations.cosmopower.CosmoPower`,
  :class:`~cosmograd.perturbations.baccoemu.BaccoEmu`).
- Standard Planck realizations in :mod:`cosmograd.cosmologies`.

.. code-block:: python

   import jax
   from cosmograd import EisensteinHu, FlatLCDM

   cosmo = FlatLCDM(H0=67.36, omega_m=0.3153)
   cosmo.luminosity_distance(1.0)  # Mpc
   jax.grad(lambda c: c.comoving_distance(1.0))(cosmo)
   EisensteinHu(cosmo).matter_power_spectrum(0.1, 0.5)  # Mpc^3

``cosmograd`` never changes JAX's global configuration. For double-precision
accuracy, set ``JAX_ENABLE_X64=1`` before starting Python.

Where to start
--------------

- :doc:`getting_started/quickstart` evaluates distances, parameter gradients,
  and a matter power spectrum.
- :doc:`user_guide/concepts` covers the protocol contract, units, pytree
  layout, and parameter defaults.
- :doc:`user_guide/backgrounds` explains the native CPL models, curvature
  handling, quadrature, and ``GenericBackground``.
- :doc:`user_guide/perturbations` documents the linear growth solver,
  Eisenstein–Hu, CosmoPower-JAX, and baccoemu backends.
- :doc:`user_guide/tutorial` computes a differentiable Fisher forecast from
  the matter power spectrum and background distances.
- :doc:`reference/api` lists every public class, function, constant, and
  protocol.

.. toctree::
   :maxdepth: 2
   :hidden:

   getting_started/index
   user_guide/index
   reference/index
