JAX transformations
===================

All background and perturbation models are JAX pytrees whose methods are pure
functions of arrays, so they compose directly with ``jax.jit``,
``jax.vmap``, ``jax.grad``, ``jax.jacfwd``, and ``jax.jacrev``.

Compile
-------

.. code-block:: python

   import jax
   import jax.numpy as jnp
   from cosmograd import EisensteinHu
   from cosmograd.cosmologies import Planck18

   k = jnp.geomspace(1e-3, 1.0, 200)
   z = jnp.array([0.0, 0.5, 1.0])

   @jax.jit
   def spectrum(cosmo):
       return EisensteinHu(cosmo).matter_power_spectrum(k[:, None], z[None, :])

   pk = spectrum(Planck18)

On native cosmologies, ``t_cmb`` and ``n_eff`` are static metadata; all other
parameter fields are traced leaves and changing their values does not trigger
recompilation. On perturbation classes, configuration flags such as
``nonlinear``, ``extrapolate``, ``extrapolation_slope_fraction``,
``k_growth``, ``cold``, ``model_name``, and ``parameters`` are static.

When passing callables (``hubble``, ``omega_m``, ``omega_k`` to
:class:`~cosmograd.GenericBackground`, or ``parameters`` to a perturbation
backend), define them at module level. JAX compares static metadata by
identity, so an inline ``lambda`` triggers a fresh compilation for every
instance.

Differentiate
-------------

Differentiating with respect to a cosmology returns a pytree of the same
structure holding partial derivatives at every parameter leaf:

.. code-block:: python

   grad = jax.grad(lambda c: c.luminosity_distance(1.0))(Planck18)
   grad.H0, grad.omega_m

For Jacobians and Fisher matrices, flatten the pytree into a single vector
with :func:`jax.flatten_util.ravel_pytree`:

.. code-block:: python

   from jax.flatten_util import ravel_pytree

   theta, unravel = ravel_pytree(Planck18)

   def log_power(vector):
       pert = EisensteinHu(unravel(vector))
       return jnp.log(pert.matter_power_spectrum(k[:, None], z[None, :])).ravel()

   jac = jax.jit(jax.jacfwd(log_power))(theta)

Internally, each numerical component supports exact differentiation:

- :meth:`~cosmograd.Background.comoving_distance` is a fixed 32-point
  Gauss–Legendre sum in :math:`\ln(1 + z)`.
- :meth:`~cosmograd.Background.redshift_at_comoving_distance` uses
  :func:`jax.lax.custom_root` with a custom JVP on the residual, so
  derivatives come from the implicit function theorem rather than unrolling
  Newton iterations.
- :meth:`~cosmograd.Background.transverse_comoving_distance` uses a Taylor
  series for :math:`|\Omega_k (H_0\chi)^2| < 10^{-2}`, keeping values and
  gradients smooth through :math:`\Omega_k = 0`.
- :func:`~cosmograd.perturbations.growth.linear_growth` uses Diffrax's
  ``DirectAdjoint``, supporting both forward- and reverse-mode
  differentiation.
- :func:`~cosmograd.perturbations.growth.matter_domination_scale_factor`
  applies ``jax.lax.stop_gradient`` to its output because it selects a grid
  index rather than a differentiable quantity.

Batch
-----

Each object holds one cosmology. To evaluate a batch of cosmologies of the
same class, stack their pytrees along a leading axis and map with
:func:`jax.vmap`:

.. code-block:: python

   from cosmograd.cosmologies import Planck13, Planck15, Planck18

   cosmos = [Planck13, Planck15, Planck18]
   stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *cosmos)

   z = jnp.linspace(0.0, 3.0, 50)
   chi = jax.jit(jax.vmap(lambda c: c.comoving_distance(z)))(stacked)  # (3, 50)

When evaluating a power spectrum on a grid of wavenumbers and redshifts, pass
broadcastable shapes ``k[:, None], z[None, :]`` rather than expanding with
``jnp.meshgrid``. Both :class:`~cosmograd.perturbations.cosmopower.CosmoPower`
and :class:`~cosmograd.perturbations.baccoemu.BaccoEmu` run their neural
networks once per element of ``z`` *before* broadcasting, so ``z[None, :]``
avoids redundant network evaluations.

Precision
---------

``cosmograd`` never changes JAX's global precision setting. Enable 64-bit mode
before importing JAX when you need full accuracy for reference comparisons or
finite-difference gradient checks:

.. code-block:: console

   $ export JAX_ENABLE_X64=1

Keep two float32 caveats in mind:

- In :func:`~cosmograd.perturbations.growth.linear_growth` with
  ``initial="meszaros"``, keep ``a_initial >= 1e-6`` in float32
  (``>= 1e-8`` in float64).
- The native ``baccoemu`` networks always evaluate in float32, even when
  ``jax_enable_x64`` is enabled. Parameter transformations outside those
  networks follow ``jax_enable_x64``.

Eager helpers
-------------

:meth:`~cosmograd.perturbations.baccoemu.BaccoEmu.check_bounds` converts
arrays to NumPy and Python floats to raise descriptive ``ValueError``
messages. Call it once on concrete values *outside* ``jax.jit``,
``jax.vmap``, and ``jax.grad``. The spectrum and growth methods themselves
never run bounds checks, so they trace cleanly.
