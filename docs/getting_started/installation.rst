Installation
============

Install ``cosmograd`` from PyPI with pip:

.. code-block:: console

   $ python -m pip install cosmograd

or add it to a project managed with ``uv``:

.. code-block:: console

   $ uv add cosmograd

``cosmograd`` requires Python 3.12 or newer and installs JAX, Diffrax,
jaxtyping, and NumPy as dependencies. For GPU or TPU support, install the
matching JAX build by following the
`JAX installation guide <https://docs.jax.dev/en/latest/installation.html>`_.

Optional emulator backends
--------------------------

The emulator backends live behind optional extras so that importing
``cosmograd`` never loads optional dependencies or downloads network weights:

.. code-block:: console

   $ uv add 'cosmograd[cosmopower]'  # CosmoPower-JAX backend
   $ uv add 'cosmograd[bacco]'       # bacco emulator backend

With ``pip``:

.. code-block:: console

   $ python -m pip install 'cosmograd[cosmopower]'
   $ python -m pip install 'cosmograd[bacco]'

Optional dependencies load only when their module is imported, and trained
emulator weights may download on first use. For ``baccoemu``, weights are
cached in your user cache directory (via ``platformdirs``) and verified
against pinned SHA-256 checksums.

Double precision
----------------

JAX computes in 32-bit floats by default. For reference comparisons,
finite-difference gradient checks, and wide-dynamic-range growth solves,
enable 64-bit mode *before* JAX is imported:

.. code-block:: console

   $ export JAX_ENABLE_X64=1

On Windows PowerShell, use ``$env:JAX_ENABLE_X64 = "1"``. Alternatively, call
``jax.config.update("jax_enable_x64", True)`` at the top of your script,
before creating any arrays. ``cosmograd`` never changes this setting itself.

Building the documentation
--------------------------

The documentation and its figures are built with Sphinx from the ``docs``
dependency group:

.. code-block:: console

   $ uv sync --group docs
   $ just docs build
