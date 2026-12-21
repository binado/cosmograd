"""Cubic splines with linear tails, batched over leading axes of the values."""

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import ArrayLike, Float, Real

__all__ = ["CubicSpline"]


def _knot_slopes(xp: Float[Array, " n"], y: Float[Array, "m n"]) -> Float[Array, "m n"]:
    """Not-a-knot cubic spline slopes at the knots, one row per spline."""
    n = xp.size
    dx = jnp.diff(xp)
    secant = jnp.diff(y, axis=1) / dx
    if n == 2:
        return jnp.concatenate([secant, secant], axis=1)
    if n == 3:
        curvature = (secant[:, 1:] - secant[:, :1]) / (xp[2] - xp[0])
        return secant[:, :1] + curvature * jnp.array([-dx[0], dx[0], dx[0] + 2 * dx[1]])
    # Not-a-knot slopes s_0..s_{n-1} solve a tridiagonal system. With
    # h_i = dx[i] and secant_i = (y_{i+1} - y_i) / h_i, interior knot i obeys
    #   h_i s_{i-1} + 2 (h_{i-1} + h_i) s_i + h_{i-1} s_{i+1}
    #       = 3 (h_i secant_{i-1} + h_{i-1} secant_i).
    # The first and last rows are the not-a-knot conditions,
    #   h_1 s_0 + span_lo s_1 = r_first,   span_hi s_{n-2} + h_{n-3} s_{n-1} = r_last,
    # with span_lo = x_2 - x_0 and span_hi = x_{n-1} - x_{n-3}. Those two rows
    # are not diagonally dominant, so solving the full system needs pivoting,
    # which not every backend's tridiagonal solver does. Instead, solve each
    # of them for the end slope and substitute it into its neighbouring row.
    # Row 1 loses its s_0 term:
    #   (2 (h_0 + h_1) - span_lo) s_1 + h_0 s_2 = b_1 - r_first,
    # and 2 (h_0 + h_1) - span_lo = h_0 + h_1 because span_lo = h_0 + h_1.
    # Row n-2 is treated the same way. The remaining system for s_1..s_{n-2}
    # has |diagonal| > |off-diagonal| in every row, so it needs no pivoting.
    span_lo = xp[2] - xp[0]
    span_hi = xp[-1] - xp[-3]
    r_first = (
        (dx[0] + 2 * span_lo) * dx[1] * secant[:, :1] + dx[0] ** 2 * secant[:, 1:2]
    ) / span_lo
    r_last = (
        dx[-1] ** 2 * secant[:, -2:-1]
        + (2 * span_hi + dx[-1]) * dx[-2] * secant[:, -1:]
    ) / span_hi

    diag = jnp.concatenate(
        [dx[:1] + dx[1:2], 2 * (dx[1:-2] + dx[2:-1]), dx[-2:-1] + dx[-1:]]
    )
    lower = jnp.concatenate([jnp.zeros(1), dx[2:]])
    upper = jnp.concatenate([dx[:-2], jnp.zeros(1)])
    rhs = 3 * (dx[1:] * secant[:, :-1] + dx[:-1] * secant[:, 1:])
    rhs = rhs.at[:, :1].add(-r_first).at[:, -1:].add(-r_last)

    inner = jax.lax.linalg.tridiagonal_solve(lower, diag, upper, rhs.T).T
    s_first = (r_first - span_lo * inner[:, :1]) / dx[1]
    s_last = (r_last - span_hi * inner[:, -1:]) / dx[-2]
    return jnp.concatenate([s_first, inner, s_last], axis=1)


@dataclasses.dataclass(frozen=True)
class CubicSpline:
    """Not-a-knot cubic spline that continues linearly beyond its end knots.

    Outside ``[xp[0], xp[-1]]`` the spline follows its endpoint tangent, so
    values and first derivatives are continuous everywhere. The values may
    carry leading batch axes, one independent spline each; evaluation
    broadcasts the query points against them, so each point is interpolated
    with the spline of its own batch element.

    Attributes
    ----------
    xp : Array
        Strictly increasing knots, shape ``(n,)``, at least two.
    y : Array
        Values at the knots, shape ``(*batch, n)``.
    slopes : Array
        Spline slopes at the knots, same shape as ``y``. Fitted from ``xp``
        and ``y`` on construction, not an argument.
    """

    xp: Float[Array, " n"]
    y: Float[Array, "*batch n"]
    slopes: Float[Array, "*batch n"] = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        slopes = _knot_slopes(self.xp, self.y.reshape(-1, self.xp.size))
        object.__setattr__(self, "slopes", slopes.reshape(self.y.shape))

    def __call__(self, x: Real[ArrayLike, "*#batch"]) -> Float[Array, "*batch"]:
        """Evaluate at ``x``, broadcast against the batch shape of the spline.

        Parameters
        ----------
        x : ArrayLike
            Query points.

        Returns
        -------
        Array
            Values with the broadcast shape of ``x`` and the batch axes.
        """
        xp, y, slopes = self.xp, self.y, self.slopes
        n = xp.size
        batch = y.shape[:-1]
        shape = jnp.broadcast_shapes(jnp.shape(x), batch)
        x = jnp.broadcast_to(x, shape)
        cell = jnp.clip(jnp.searchsorted(xp, x, side="right") - 1, 0, n - 2)

        # Number the splines and look up value ``[spline, knot]`` for every query.
        # Indexing the flattened (spline, knot) table keeps the gradient with
        # respect to ``y`` the size of ``y``, instead of one copy per query.
        spline_id = jnp.broadcast_to(jnp.arange(math.prod(batch)).reshape(batch), shape)

        def at(a: Array, offset: int) -> Array:
            return a.reshape(-1, n)[spline_id, cell + offset]

        h = xp[cell + 1] - xp[cell]
        t = x - xp[cell]
        y0 = at(y, 0)
        s0, s1 = at(slopes, 0), at(slopes, 1)
        secant = (at(y, 1) - y0) / h
        c1 = (3 * secant - 2 * s0 - s1) / h
        c0 = (s0 + s1 - 2 * secant) / h**2
        inner = ((c0 * t + c1) * t + s0) * t + y0
        lo = y[..., 0] + slopes[..., 0] * (x - xp[0])
        hi = y[..., -1] + slopes[..., -1] * (x - xp[-1])
        return jnp.where(x < xp[0], lo, jnp.where(x > xp[-1], hi, inner))


def _unflatten(_: None, children: tuple[Any, Any, Any]) -> CubicSpline:
    # Bypass __init__ so rebuilding a pytree reuses the fitted slopes.
    spline = object.__new__(CubicSpline)
    for name, child in zip(("xp", "y", "slopes"), children, strict=True):
        object.__setattr__(spline, name, child)
    return spline


jax.tree_util.register_pytree_node(
    CubicSpline, lambda s: ((s.xp, s.y, s.slopes), None), _unflatten
)
