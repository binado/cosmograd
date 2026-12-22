"""Scale-independent linear growth on a supplied expansion history."""

from typing import Literal

import diffrax
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike
from jaxtyping import Float, Real

from ..background import Background

__all__ = ["linear_growth", "matter_domination_scale_factor"]


def _growth_rhs(x: Real[ArrayLike, ""], y: Array, background: Background) -> Array:
    """Evolve (D/a, a^(1/2) (H/H0) dD/d ln a) without differentiating H."""
    x = jnp.asarray(x)
    z = jnp.expm1(-x)
    a32_e = (
        jnp.exp(1.5 * x) * background.hubble_parameter(z) / background.hubble_constant
    )
    omega_m = background.matter_density_parameter(z)
    g, u = y
    return jnp.stack((u / a32_e - g, 1.5 * (a32_e * omega_m * g - u)))


def matter_domination_scale_factor(
    background: Background,
    *,
    a_min: float = 1e-3,
    n: int = 256,
) -> Float[Array, ""]:
    """Scale factor at which matter is the largest fraction of the density.

    This is the epoch where radiation on one side and dark energy and
    curvature on the other are jointly least important, which makes it the
    natural place to start :func:`linear_growth` with matter-era initial
    conditions.

    Parameters
    ----------
    background : Background
        Matter density parameter as a function of redshift.
    a_min : float, default 0.001
        Smallest scale factor considered, in (0, 1). Returned when the matter
        fraction only grows towards the past, as it does without radiation.
        Static.
    n : int, default 256
        Number of log-spaced scale factors searched in ``[a_min, 1]``. Static.

    Returns
    -------
    Array
        The scale factor on the grid that maximises :math:`\\Omega_m(a)`,
        scalar. Its gradient is stopped: it is a choice of where to start an
        integration, not a quantity to differentiate.
    """
    a = jnp.geomspace(a_min, 1.0, n)
    omega_m = background.matter_density_parameter(1 / a - 1)
    return jax.lax.stop_gradient(a[jnp.argmax(omega_m)])


def linear_growth(
    background: Background,
    z: Real[ArrayLike, "*shape"],
    *,
    normalize: bool = True,
    a_initial: Real[ArrayLike, ""] = 1e-3,
    initial: Literal["matter", "curvature", "meszaros"] = "matter",
    rtol: float | None = None,
    atol: float | None = None,
    max_steps: int = 512,
) -> tuple[Float[Array, "*shape"], Float[Array, "*shape"]]:
    r"""Solve for linear growth D and logarithmic growth rate f with Diffrax.

    Parameters
    ----------
    background : Background
        Expansion history and matter density. Must be a JAX pytree to
        differentiate or batch over cosmological parameters.
    z : ArrayLike
        Redshifts in [0, 1/a_initial - 1], in any order and shape.
    normalize : bool, default True
        Return D(z)/D(0). If False, retain the chosen initial normalization at
        the initial scale factor. Does not affect f. Static. With
        ``initial="meszaros"``, the unnormalized amplitude depends on
        ``a_initial`` and is not D = a in the matter era.
    a_initial : ArrayLike, default 0.001
        Initial scale factor, in (0, 1), at or below ``1 / (1 + z_max)``.
        With ``initial="matter"`` it must lie in matter domination, with
        negligible radiation, curvature and dark energy. The default (z = 999)
        is appropriate only for radiation-free backgrounds (``t_cmb=0``);
        backgrounds with radiation need a larger value, bounded above by the
        requirement that dark energy and curvature stay negligible.
        :func:`matter_domination_scale_factor` returns the best compromise.
        With ``initial="meszaros"`` it must lie where matter and radiation
        dominate, with negligible curvature and dark energy. ``1e-5`` is a good
        choice, covering z up to about 1e5. Much smaller values lose precision
        without raising: keep it at least ``1e-8`` in float64 and ``1e-6`` in
        float32.
    initial : {"matter", "curvature", "meszaros"}, default "matter"
        Curvature includes the first-order correction to matter-era D and f.
        Initial conditions at ``a_initial``. ``"matter"`` starts from the
        matter-era growing mode, :math:`D = a`. ``"meszaros"`` starts from the
        radiation+matter growing mode, so the solve can start in the radiation
        era; see Notes for the redshifts at which the result is accurate.
        Static.
    rtol, atol : float, optional
        Relative and absolute tolerances for the state
        (D/a, a^(1/2) (H/H_0) dD/d ln a). Defaults are max(1e-8, 10 eps) and
        max(1e-10, 10 eps), respectively, where eps is machine precision in
        the active JAX floating dtype.
    max_steps : int, default 512
        Maximum integration steps and dense-output storage. Static.

    Returns
    -------
    D, f : Array
        Growth and f = d ln D / d ln a, each with the shape of z.

    Notes
    -----
    For pressureless clustering matter in GR, with other components smooth
    on the scales of interest, the subhorizon growth equation is

    .. math::

        D'' + \bigl(2 + (\ln H)'\bigr)D' - \tfrac32\Omega_m(a)D = 0,

    with primes denoting derivatives with respect to :math:`x = \ln a`.
    Multiplying by :math:`a^2 E(a)`, where :math:`E(a) = H(a)/H_0`, puts the
    equation in Sturm–Liouville form without derivatives of :math:`H`:

    .. math::

        \bigl(a^2 E\, D'\bigr)' = \tfrac32 a^2 E\,\Omega_m(a)D.

    To factor out the matter-era behaviour :math:`D \propto a` and
    :math:`E \propto a^{-3/2}`, the solver evolves the dimensionless state

    .. math::

        g = \frac{D}{a}, \qquad u = a^{1/2} E\, D' = a^{3/2} E\,(g + g').

    Substituting :math:`a^2 E\, D' = a^{3/2} u` into the Sturm–Liouville
    equation and using :math:`(a^{3/2} u)' = a^{3/2}(\tfrac32 u + u')` gives
    the first-order system

    .. math::

        g' &= \frac{u}{a^{3/2} E(a)} - g, \\
        u' &= \tfrac32\bigl(a^{3/2} E(a)\Omega_m(a)g - u\bigr),

    with initial conditions

    .. math::

        g(a_i) = D(a_i)/a_i, \qquad u(a_i) = a_i^{3/2} E(a_i) g(a_i) f(a_i),

    from which the growth factor and logarithmic growth rate are recovered as

    .. math::

        D(a) = a\,g(a), \qquad
        f(a) = \frac{D'}{D} = \frac{u(a)}{a^{3/2} E(a)\,g(a)}.

    With ``initial="matter"``, :math:`f(a_i) = 1` and :math:`D(a_i) = a_i`,
    as appropriate in matter domination with negligible radiation, curvature
    and dark energy.

    With ``initial="curvature"``, use the growing solution for matter and
    curvature to first order in :math:`x=\Omega_k a_i/\Omega_m`.
    Substitution in the growth equation gives :math:`g_i=1-4x/7`
    and :math:`g_i f_i=1-8x/7`. Radiation and dark energy must be
    negligible at the start.

    With ``initial="meszaros"``, the growing mode in a universe containing
    only matter and radiation is [Meszaros74]_

    .. math::

        D \propto 1 + \tfrac{3}{2} y, \qquad
        y = \frac{\Omega_m(a)}{\Omega_r(a)}, \qquad
        f = \frac{3y}{2 + 3y} = \frac{3\Omega_m(a)}{2 + \Omega_m(a)},

    where the last equality uses :math:`\Omega_m + \Omega_r = 1`. The initial
    amplitude is arbitrary and fixed by :math:`D(a_i) = a_i`.

    The equation treats all of :math:`\Omega_m` as pressureless and subhorizon.
    Near and before recombination, baryons are coupled to photons, and large
    scales are close to or outside the horizon. For a Planck-like flat LCDM
    cosmology with ``initial="meszaros"``, :math:`[D(z) / D(5)]^2` differs from
    the CAMB power ratio by:

    - ``z <= 100``: below 0.05% for k in [0.1, 1] 1/Mpc, below 0.8% at
      k = 0.01 1/Mpc;
    - ``z = 200``: 0.2% and 3%;
    - ``z = 1000``: 5-7% and 84%.

    Treat z up to about 200 as accurate and up to about 1000 as indicative; use
    a Boltzmann code where more is needed there.

    This supports curvature and smooth dark energy through the supplied
    background; it does not model scale-dependent growth from massive
    neutrinos or modified gravity.

    Radiation in the supplied H(a) is included, but the matter-era initial
    conditions are inappropriate during radiation domination. Choose
    a_initial in the regime the initial conditions assume and check
    sensitivity to that choice; solver tolerances do not control the
    initial-condition approximation. For a default flat LCDM background with
    radiation, using the default matter-era a_initial shifts D and f by
    roughly 1e-4 to 1e-3.

    A single Tsit5 solve runs from ln(a_initial) to today. Dense output handles
    unsorted, repeated and multidimensional redshifts without extra solves.
    DirectAdjoint supports both forward- and reverse-mode differentiation.
    No inputs are validated. Redshifts outside [0, 1/a_initial - 1] return NaN.
    Solver failures, such as exceeding ``max_steps``, raise an error; under
    :func:`jax.jit` this surfaces as a runtime error from an Equinox callback.

    Raises
    ------
    ValueError
        If the initial condition name is unknown.

    References
    ----------
    .. [Meszaros74] P. Mészáros (1974), "The behaviour of point masses in an
       expanding cosmological substratum", A&A 37, 225–228.
    """
    if initial not in ("matter", "curvature", "meszaros"):
        raise ValueError(f"unknown initial conditions {initial!r}")
    z = jnp.asarray(z, dtype=float)
    eps = float(jnp.finfo(z.dtype).eps)
    rtol = max(1e-8, 10 * eps) if rtol is None else rtol
    atol = max(1e-10, 10 * eps) if atol is None else atol
    a_initial = jnp.asarray(a_initial, dtype=z.dtype)
    z_initial = 1 / a_initial - 1
    u0 = (
        a_initial**1.5
        * background.hubble_parameter(z_initial)
        / background.hubble_constant
    )
    g0 = jnp.ones_like(u0)
    if initial == "curvature":
        correction = _growth_correction(background, a_initial)
        g0 = g0 + correction
        u0 = u0 * (1 + 2 * correction)
    if initial == "meszaros":
        omega_m = background.matter_density_parameter(z_initial)
        u0 = u0 * 3 * omega_m / (2 + omega_m)
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(_growth_rhs),
        diffrax.Tsit5(),
        t0=jnp.log(a_initial),
        t1=0.0,
        dt0=0.01,
        y0=jnp.stack((g0, u0)),
        args=background,
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
        saveat=diffrax.SaveAt(dense=True),
        adjoint=diffrax.DirectAdjoint(),
        max_steps=max_steps,
        throw=True,
    )
    x = -jnp.log1p(z)
    values = jax.vmap(solution.evaluate)(x.reshape(-1)).reshape(*z.shape, 2)
    g, u = values[..., 0], values[..., 1]
    d = g / (1 + z)
    if normalize:
        d = d / solution.evaluate(0.0)[0]
    a32_e = (
        (1 + z) ** -1.5 * background.hubble_parameter(z) / background.hubble_constant
    )
    return d, u / (a32_e * g)


def _growth_correction(
    background: Background, a: Float[Array, "..."]
) -> Float[Array, "..."]:
    """First variation of D/a for the growing matter-plus-curvature solution."""
    return (
        4
        * background.spatial_curvature
        * a
        / (7 * background.matter_density_parameter(0.0) * background.hubble_constant**2)
    )
