"""Linear and nonlinear power spectra of one bacco cosmology at one redshift.

Pure ``jax.numpy`` ports of ``baccoemu.Matter_powerspectrum.get_linear_pk`` and
``get_nonlinear_pk`` with their default settings (no-wiggles BAO smearing, no
baryonic boost), for both cold and total matter. Wavenumbers are in h/Mpc and
spectra in (Mpc/h)^3, as in ``baccoemu``.

The nonlinear pipeline:

1. Linear emulator returns :math:`P_{\\rm lin}(k)` on ``k_lin``.
2. No-wiggles emulator:

   .. math::

       P_{\\rm nw}(k) = \\mathrm{ratio}(k) P_{\\rm lin}(k),

   with the ratio forced to 1 for :math:`k > 0.8\\,h\\,\\mathrm{Mpc}^{-1}`.
3. Smeared BAO:

   .. math::

       P_{\\rm smeared}(k) = G(k) P_{\\rm lin}(k) + [1 - G(k)] P_{\\rm nw}(k),
       \\qquad
       G(k) = \\exp\\left(-\\frac{k^2 \\sigma_*^2}{2}\\right),

   where

   .. math::

       \\sigma_*^2 = \\frac{1}{3\\pi^2} \\int k P_{\\rm lin}(k) \\mathrm{d}\\ln k.
4. Nonlinear emulator:

   .. math::

       P_{\\rm nl,cold}(k) = Q(k) P_{\\rm smeared}(k)

   on ``k_nl``. For total matter,

   .. math::

       P_{\\rm nl,tot}(k) = (1 - f_\\nu)^2
       [P_{\\rm nl,cold}(k) - P_{\\rm lin,cold}(k)] + P_{\\rm lin,tot}(k).
5. The boost :math:`P_{\\rm nl}/P_{\\rm lin}` is interpolated with a cubic
   spline in :math:`\\ln k` and set to 1 below ``k_nl[0]``; it multiplies
   :math:`P_{\\rm lin}` interpolated with a cubic spline in
   :math:`\\ln k`–:math:`\\ln P`.
"""

from collections.abc import Mapping

import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import Float, Int

from ._emulator import (
    LINEAR_KEYS,
    NONLINEAR_KEYS,
    SIGMA8_KEYS,
    Emulator,
)

__all__ = [
    "AS_REF",
    "NU_DENSITY",
    "Params",
    "amplitudes",
    "interp_extrap",
    "interp_extrap_rows",
    "linear_log_pk",
    "nonlinear_boost",
]

Params = Mapping[str, Float[Array, ""]]
"""Scalar parameters of one cosmology, keyed by ``baccoemu`` name."""

AS_REF = 1e-9
"""Primordial amplitude at which the linear and sigma8 networks are trained."""
K_PIVOT = 0.05
"""Pivot scale of ``A_s`` and ``ns`` in 1/Mpc."""
NU_DENSITY = 93.14
"""``omega_nu h^2 = neutrino_mass / NU_DENSITY``, with the mass in eV."""
_K_NOWIGGLE_MAX = 0.8  # h/Mpc, above which P_nw = P_lin


def _knot_slopes(
    xp: Float[Array, " n"], rows: Float[Array, "m n"]
) -> tuple[Float[Array, "m n"], Float[Array, "m n-1"]]:
    """Not-a-knot cubic spline slopes at the knots, and the secant slopes."""
    n = xp.size
    dx = jnp.diff(xp)
    secant = jnp.diff(rows, axis=1) / dx
    if n == 2:
        return jnp.concatenate([secant, secant], axis=1), secant
    if n == 3:
        curvature = (secant[:, 1:] - secant[:, :1]) / (xp[2] - xp[0])
        slopes = secant[:, :1] + curvature * jnp.array(
            [-dx[0], dx[0], dx[0] + 2 * dx[1]]
        )
        return slopes, secant
    span_lo = xp[2] - xp[0]
    span_hi = xp[-1] - xp[-3]
    diag = jnp.concatenate([dx[1:2], 2 * (dx[:-1] + dx[1:]), dx[-2:-1]])
    lower = jnp.concatenate([jnp.zeros(1), dx[1:], span_hi[None]])
    upper = jnp.concatenate([span_lo[None], dx[:-1], jnp.zeros(1)])
    rhs = jnp.concatenate(
        [
            (
                (dx[0] + 2 * span_lo) * dx[1] * secant[:, :1]
                + dx[0] ** 2 * secant[:, 1:2]
            )
            / span_lo,
            3 * (dx[1:] * secant[:, :-1] + dx[:-1] * secant[:, 1:]),
            (
                dx[-1] ** 2 * secant[:, -2:-1]
                + (2 * span_hi + dx[-1]) * dx[-2] * secant[:, -1:]
            )
            / span_hi,
        ],
        axis=1,
    )
    slopes = jax.lax.linalg.tridiagonal_solve(lower, diag, upper, rhs.T).T
    return slopes, secant


def interp_extrap_rows(
    x: Float[Array, "*shape"],
    index: Int[Array, "*shape"],
    xp: Float[Array, " n"],
    rows: Float[Array, "m n"],
) -> Float[Array, "*shape"]:
    """Evaluate per-row cubic splines at ``(x, index)`` with linear end tails.

    Each row of ``rows`` is interpolated with a not-a-knot cubic spline on
    ``xp``, fitted once per row. Outside ``[xp[0], xp[-1]]`` each row continues
    along its endpoint tangent, keeping values and first derivatives continuous
    everywhere.

    Parameters
    ----------
    x : Array
        Points at which to evaluate.
    index : Array
        Row index in ``rows`` for each element of ``x``, same shape as ``x``.
    xp : Array
        Strictly increasing abscissae, at least two points.
    rows : Array
        Values at ``xp`` for each row, shape ``(m, n)``.

    Returns
    -------
    Array
        Interpolated or extrapolated values, with the shape of ``x``.
    """
    slopes, secant = _knot_slopes(xp, rows)
    cell = jnp.clip(jnp.searchsorted(xp, x, side="right") - 1, 0, xp.size - 2)
    h = xp[cell + 1] - xp[cell]
    t = x - xp[cell]
    y0 = rows[index, cell]
    s0 = slopes[index, cell]
    s1 = slopes[index, cell + 1]
    sec = secant[index, cell]
    c1 = (3 * sec - 2 * s0 - s1) / h
    c0 = (s0 + s1 - 2 * sec) / h**2
    inner = ((c0 * t + c1) * t + s0) * t + y0
    lo = rows[index, 0] + slopes[index, 0] * (x - xp[0])
    hi = rows[index, -1] + slopes[index, -1] * (x - xp[-1])
    return jnp.where(x < xp[0], lo, jnp.where(x > xp[-1], hi, inner))


def interp_extrap(
    x: Float[Array, "*shape"],
    xp: Float[Array, " n"],
    fp: Float[Array, " n"],
) -> Float[Array, "*shape"]:
    """Not-a-knot cubic spline with linear tangent extrapolation at both ends.

    Values and first derivatives are continuous everywhere, including at
    ``xp[0]`` and ``xp[-1]``.

    Parameters
    ----------
    x : Array
        Points at which to evaluate.
    xp : Array
        Strictly increasing abscissae, at least two points.
    fp : Array
        Values at ``xp``.

    Returns
    -------
    Array
        Interpolated or extrapolated values, with the shape of ``x``.
    """
    return interp_extrap_rows(x, jnp.zeros(x.shape, dtype=int), xp, fp[None, :])


def _stack(p: Params, keys: tuple[str, ...]) -> Float[Array, " n"]:
    return jnp.stack([p[key] for key in keys])


def amplitudes(emu: Emulator, p: Params) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """Convert between ``A_s`` and ``sigma8_cold``.

    Parameters
    ----------
    emu : Emulator
        Loaded emulator.
    p : Params
        Every key of ``SIGMA8_KEYS`` and exactly one of ``A_s`` and
        ``sigma8_cold``.

    Returns
    -------
    A_s, sigma8_cold : Array
        Both amplitudes, scalars. ``sigma8_cold`` is at z = 0.
    """
    sigma8_ref = emu.sigma8(_stack(p, SIGMA8_KEYS))[0]
    if "A_s" in p:
        return p["A_s"], sigma8_ref * jnp.sqrt(p["A_s"] / AS_REF)
    return AS_REF * (p["sigma8_cold"] / sigma8_ref) ** 2, p["sigma8_cold"]


def linear_log_pk(emu: Emulator, p: Params, *, cold: bool) -> Float[Array, " k_lin"]:
    """Natural log of the linear power spectrum on ``emu.k_lin``.

    Parameters
    ----------
    emu : Emulator
        Loaded emulator.
    p : Params
        Every key of ``LINEAR_KEYS`` plus ``A_s`` and ``ns``.
    cold : bool
        Cold (CDM + baryons) instead of total matter.

    Returns
    -------
    Array
        :math:`\\ln P_\\mathrm{lin}` with P in (Mpc/h)^3, shape ``(n_k_lin,)``.
    """
    mlp, mean = (
        (emu.linear_cold, emu.linear_cold_mean)
        if cold
        else (emu.linear_total, emu.linear_total_mean)
    )
    log_pk = mlp(_stack(p, LINEAR_KEYS)) + mean
    log_tilt = (p["ns"] - 1.0) * jnp.log(emu.k_lin * p["hubble"] / K_PIVOT)
    return log_pk + jnp.log(p["A_s"] / AS_REF) + log_tilt


def nonlinear_boost(
    emu: Emulator,
    p: Params,
    log_pk_cold: Float[Array, " k_lin"],
    log_pk: Float[Array, " k_lin"],
    *,
    cold: bool,
) -> Float[Array, " k_nl"]:
    """Nonlinear-to-linear ratio :math:`P_\\mathrm{nl} / P_\\mathrm{lin}` on ``emu.k_nl``.

    Parameters
    ----------
    emu : Emulator
        Loaded emulator.
    p : Params
        Every key of ``NONLINEAR_KEYS``.
    log_pk_cold : Array
        Linear cold-matter :func:`linear_log_pk` for the same cosmology.
    log_pk : Array
        Linear :func:`linear_log_pk` of the requested species; the same as
        ``log_pk_cold`` when ``cold`` is true.
    cold : bool
        Cold (CDM + baryons) instead of total matter.

    Returns
    -------
    Array
        The boost, shape ``(n_k_nl,)``.
    """
    log_k_lin = jnp.log(emu.k_lin)
    log_k_nl = jnp.log(emu.k_nl)
    pk_cold = jnp.exp(log_pk_cold)
    pk_cold_nl = jnp.exp(interp_extrap(log_k_nl, log_k_lin, log_pk_cold))

    log_ratio = emu.no_wiggles(_stack(p, LINEAR_KEYS)) + emu.no_wiggles_mean
    log_ratio = jnp.where(emu.k_lin > _K_NOWIGGLE_MAX, 0.0, log_ratio)
    ratio_nl = jnp.exp(jnp.interp(log_k_nl, log_k_lin, log_ratio, left=0.0, right=0.0))

    sigma_star_2 = jnp.trapezoid(emu.k_lin * pk_cold, x=log_k_lin) / (3 * jnp.pi**2)
    damping = jnp.exp(-0.5 * emu.k_nl**2 * sigma_star_2)
    pk_smeared = pk_cold_nl * (damping + ratio_nl * (1 - damping))

    lo, hi = emu.bounds_nonlinear[:, 0], emu.bounds_nonlinear[:, 1]
    x_nl = (_stack(p, NONLINEAR_KEYS) - lo) / (hi - lo)
    q = jnp.exp(emu.nonlinear(x_nl) + emu.nonlinear_mean)
    if cold:
        return q * pk_smeared / pk_cold_nl

    omega_nu = p["neutrino_mass"] / NU_DENSITY / p["hubble"] ** 2
    f_nu = omega_nu / (p["omega_cold"] + omega_nu)
    pk_nl = jnp.exp(interp_extrap(log_k_nl, log_k_lin, log_pk))
    return ((1 - f_nu) ** 2 * (q * pk_smeared - pk_cold_nl) + pk_nl) / pk_nl
