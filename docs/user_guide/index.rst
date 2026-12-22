User guide
==========

Start with the design conventions and protocol contract, then explore the
background models, perturbation backends, and JAX transformation behaviour.
The tutorial puts everything together in a differentiable Fisher forecast.

- :doc:`concepts`: the :class:`~cosmograd.Background` and
  :class:`~cosmograd.Perturbations` protocols, units, pytree layout, and
  parameter defaults.
- :doc:`backgrounds`: native CPL and :math:`\Lambda\mathrm{CDM}` models,
  curvature, quadrature, inversion, and :class:`~cosmograd.GenericBackground`.
- :doc:`perturbations`: linear growth ODE, :class:`~cosmograd.EisensteinHu`,
  and the optional CosmoPower-JAX and baccoemu backends.
- :doc:`jax`: compiling, differentiating, batching, precision, and eager
  helpers.
- :doc:`tutorial`: a differentiable Fisher forecast combining matter power
  spectra and geometric distances.

.. toctree::
   :maxdepth: 1
   :hidden:

   concepts
   backgrounds
   perturbations
   jax
   tutorial
