Differentiable Fisher forecast
==============================

Because every cosmology in ``cosmograd`` is a JAX pytree, computing a Fisher
information matrix requires no finite-difference step tuning. This tutorial
combines linear matter power spectra from :class:`~cosmograd.EisensteinHu`
with geometric distances from :data:`~cosmograd.cosmologies.Planck18` to
forecast cosmological parameter constraints in a single compiled Jacobian.

Setup
-----

Define a fiducial cosmology, a logarithmic wavenumber grid covering
:math:`10^{-3} \le k \le 0.3\,\mathrm{Mpc}^{-1}`, and three redshift shells
centered at :math:`z = 0.5, 1.0, 1.5`. We flatten the pytree leaves
``(H0, omega_m, omega_b, n_s, ln10as)`` into a parameter vector with
:func:`jax.flatten_util.ravel_pytree`.

.. plot::
   :context:
   :nofigs:
   :include-source: true

   import jax
   import jax.numpy as jnp
   import matplotlib.pyplot as plt
   import numpy as np
   from jax.flatten_util import ravel_pytree

   from cosmograd import EisensteinHu
   from cosmograd.cosmologies import Planck18

   jax.config.update("jax_enable_x64", True)

   names = ["H0", "omega_m", "omega_b", "n_s", "ln10as"]
   labels = [r"$H_0$", r"$\Omega_m$", r"$\Omega_b$", r"$n_s$", r"$\ln(10^{10} A_s)$"]
   fiducial = Planck18
   theta0, unravel = ravel_pytree(fiducial)

   k = jnp.geomspace(1e-3, 0.3, 120)
   z = jnp.array([0.5, 1.0, 1.5])

Parameter response of the power spectrum
----------------------------------------

Compute the full Jacobian :math:`\partial \ln P(k, z) / \partial \theta` in
one forward-mode pass with :func:`jax.jacfwd`:

.. plot::
   :context: close-figs
   :nofigs:
   :include-source: true

   def log_power(theta):
       pert = EisensteinHu(unravel(theta))
       return jnp.log(pert.matter_power_spectrum(k[:, None], z[None, :]))

   jac_pk = jax.jit(jax.jacfwd(log_power))(theta0)  # shape (120, 3, 5)

Scaling each derivative by the fiducial parameter value shows the fractional
response of :math:`P(k, z)` to a unit fractional change in each parameter:

.. plot::
   :context: close-figs
   :caption: Logarithmic derivatives of the z = 1.0 linear matter power
             spectrum with respect to each cosmological parameter, scaled by
             its fiducial value.
   :alt: Curves of scaled d ln P / d theta versus wavenumber k at z = 1.0
         for H0, omega_m, omega_b, n_s, and ln10as.

   k_np = np.asarray(k)
   fig, ax = plt.subplots(figsize=(6.5, 4.2))
   for idx, (label, val) in enumerate(zip(labels, np.asarray(theta0))):
       ax.semilogx(k_np, val * np.asarray(jac_pk[:, 1, idx]), label=label)
   ax.axhline(0.0, color="0.6", lw=0.8)
   ax.set_xlabel(r"$k\;[\mathrm{Mpc}^{-1}]$")
   ax.set_ylabel(r"$\theta_i\,\partial \ln P(k, z=1) / \partial \theta_i$")
   ax.legend(ncol=2, fontsize=9)
   ax.grid(alpha=0.3)
   fig.tight_layout()

Fisher matrix and geometric degeneracy breaking
-----------------------------------------------

For an illustrative mode-counting uncertainty on :math:`\ln P(k, z)` in a
survey shell of volume :math:`V = 5\,\mathrm{Gpc}^3`, we take a diagonal
relative error :math:`\sigma_{\ln P}` scaling inversely with the square root
of the number of modes per logarithmic bin,
:math:`N_k = V k^3 \Delta\ln k / (2\pi^2)`, and add a modest noise floor.
Then the power-spectrum Fisher matrix is :math:`F_P = J_P^\top C_P^{-1} J_P`:

.. plot::
   :context: close-figs
   :nofigs:
   :include-source: true

   dlogk = jnp.log(k[1] / k[0])
   volume = 5e9  # Mpc^3
   n_modes = volume * k[:, None] ** 3 * dlogk / (2 * jnp.pi**2)
   sigma_ln_p = jnp.broadcast_to(jnp.sqrt(2.0 / n_modes) + 0.005, (k.size, z.size))

   j_p = (jac_pk / sigma_ln_p[:, :, None]).reshape(-1, theta0.size)
   fisher_pk = j_p.T @ j_p

Now add 1 per cent distance constraints on :math:`D_M(z)` and :math:`H(z)` at
the same redshifts, again differentiated with ``jax.jacfwd``:

.. plot::
   :context: close-figs
   :nofigs:
   :include-source: true

   def log_geometry(theta):
       cosmo = unravel(theta)
       return jnp.concatenate([
           jnp.log(cosmo.transverse_comoving_distance(z)),
           jnp.log(cosmo.hubble_parameter(z)),
       ])

   jac_geo = jax.jit(jax.jacfwd(log_geometry))(theta0)
   sigma_geo = 0.01
   j_g = jac_geo / sigma_geo
   fisher_total = fisher_pk + j_g.T @ j_g

   cov_pk = np.linalg.inv(np.asarray(fisher_pk))
   cov_total = np.linalg.inv(np.asarray(fisher_total))

Plot the marginalised 68 per cent and 95 per cent confidence ellipses in the
:math:`(\Omega_m, H_0)` plane:

.. plot::
   :context: close-figs
   :caption: Marginalised 1-sigma and 2-sigma Fisher ellipses for (omega_m, H0)
             from P(k, z) alone (dashed) and combined with 1 per cent D_M(z)
             and H(z) distance constraints (solid).
   :alt: Confidence ellipses in the omega_m versus H0 plane comparing power
         spectrum alone against power spectrum plus geometric distances.

   from matplotlib.patches import Ellipse

   def add_ellipse(ax, cov, center, n_sigma, **kwargs):
       vals, vecs = np.linalg.eigh(cov)
       angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
       width, height = 2 * n_sigma * np.sqrt(vals)
       ax.add_patch(Ellipse(center, width, height, angle=angle, **kwargs))

   idx = [names.index("omega_m"), names.index("H0")]
   center = np.asarray(theta0)[idx]

   fig, ax = plt.subplots(figsize=(6.0, 4.5))
   for n_sig, ls in [(1.52, "-"), (2.48, "--")]:
       add_ellipse(ax, cov_pk[np.ix_(idx, idx)], center, n_sig,
                   fill=False, edgecolor="C0", lw=1.5, ls=ls,
                   label=r"$P(k, z)$ only" if n_sig == 1.52 else None)
       add_ellipse(ax, cov_total[np.ix_(idx, idx)], center, n_sig,
                   fill=False, edgecolor="C1", lw=1.8, ls=ls,
                   label=r"$P(k, z) + D_M, H$" if n_sig == 1.52 else None)

   ax.plot(*center, "k+", ms=9, mew=1.5, label="fiducial")
   ax.set_xlabel(r"$\Omega_m$")
   ax.set_ylabel(r"$H_0\;[\mathrm{km\,s^{-1}\,Mpc^{-1}}]$")
   ax.legend()
   ax.grid(alpha=0.3)
   fig.tight_layout()

Swapping backends
-----------------

Because every backend implements the same :class:`~cosmograd.Background` and
:class:`~cosmograd.Perturbations` protocols, switching from
:class:`~cosmograd.EisensteinHu` to
:class:`~cosmograd.perturbations.cosmopower.CosmoPower` or
:class:`~cosmograd.perturbations.baccoemu.BaccoEmu`—or replacing
:class:`~cosmograd.FlatLCDM` with :class:`~cosmograd.W0WaCDM`—leaves the
Jacobian and Fisher matrix code unchanged.

Next steps
----------

- Browse :doc:`/reference/api` for the full list of classes, parameters, and
  conventions.
- Explore ``notebooks/perturbation_benchmark.py`` in the repository for a
  comparison of :class:`~cosmograd.EisensteinHu`,
  :class:`~cosmograd.perturbations.cosmopower.CosmoPower`, and
  :class:`~cosmograd.perturbations.baccoemu.BaccoEmu` against CAMB.
