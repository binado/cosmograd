import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cosmograd.perturbations.baccoemu._power import interp_extrap, interp_extrap_rows

interpax = pytest.importorskip("interpax")


def knots(n: int, uniform: bool) -> jax.Array:
    if uniform:
        return jnp.linspace(-1.0, 2.5, n)
    gaps = np.random.default_rng(0).uniform(0.3, 3.0, n - 1)
    return jnp.asarray(np.concatenate([[0.0], np.cumsum(gaps)]))


@pytest.mark.parametrize("n", [2, 3, 4, 5, 12, 60])
@pytest.mark.parametrize("uniform", [True, False], ids=["uniform", "irregular"])
def test_interp_extrap_rows_matches_interpax(n: int, uniform: bool) -> None:
    xp = knots(n, uniform)
    rng = np.random.default_rng(1)
    rows = jnp.asarray(rng.normal(size=(3, n)))
    cs = interpax.CubicSpline(xp, rows.T, axis=0, extrapolate=True, check=False)

    span = xp[-1] - xp[0]
    x = jnp.linspace(xp[0] - 0.5 * span, xp[-1] + 0.5 * span, 200)
    x = jnp.concatenate([x, xp])
    for row in range(3):
        index = jnp.full(x.shape, row)
        got = interp_extrap_rows(x, index, xp, rows)
        inside = (x >= xp[0]) & (x <= xp[-1])
        np.testing.assert_allclose(
            got[inside], cs(x[inside])[:, row], rtol=1e-9, atol=1e-9
        )
        lo, hi = xp[0], xp[-1]
        slope_lo = cs(lo, nu=1)[row]
        slope_hi = cs(hi, nu=1)[row]
        np.testing.assert_allclose(
            got[x < lo], rows[row, 0] + slope_lo * (x[x < lo] - lo), rtol=1e-9
        )
        np.testing.assert_allclose(
            got[x > hi], rows[row, -1] + slope_hi * (x[x > hi] - hi), rtol=1e-9
        )


def test_interp_extrap_rows_selects_row_per_point() -> None:
    xp = knots(8, uniform=False)
    rows = jnp.asarray(np.random.default_rng(2).normal(size=(4, 8)))
    x = jnp.linspace(xp[0], xp[-1], 12)
    index = jnp.arange(12) % 4
    got = interp_extrap_rows(x, index, xp, rows)
    expected = [
        interp_extrap_rows(x[i : i + 1], jnp.array([0]), xp, rows[index[i]][None])[0]
        for i in range(12)
    ]
    np.testing.assert_allclose(got, jnp.stack(expected))


def test_interp_extrap_reproduces_cubic_inside_range() -> None:
    xp = jnp.linspace(-1.0, 2.5, 8)

    def cubic(x: jax.Array) -> jax.Array:
        return 0.4 * x**3 - 1.2 * x**2 + 0.7 * x - 0.3

    xq = jnp.linspace(-1.0, 2.5, 50)
    np.testing.assert_allclose(
        interp_extrap(xq, xp, cubic(xp)), cubic(xq), rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize("edge_index", [0, -1], ids=["low", "high"])
def test_interp_extrap_is_c1_with_linear_tails(edge_index: int) -> None:
    xp = jnp.linspace(0.0, 3.0, 12)
    fp = jnp.sin(xp)
    edge = xp[edge_index]

    def f(x: jax.Array) -> jax.Array:
        return interp_extrap(x, xp, fp)

    df = jax.grad(f)

    eps = 1e-5
    vals = jnp.array([f(edge - eps), f(edge), f(edge + eps)])
    derivs = jnp.array([df(edge - eps), df(edge), df(edge + eps)])
    np.testing.assert_allclose(vals, vals[1], atol=1e-4)
    np.testing.assert_allclose(derivs, derivs[1], atol=1e-4)

    far = edge - 2.0 if edge_index == 0 else edge + 2.0
    np.testing.assert_allclose(f(far), fp[edge_index] + df(edge) * (far - edge))


def test_interp_extrap_rows_handles_two_knots() -> None:
    xp = jnp.array([1.0, 3.0])
    rows = jnp.array([[2.0, 6.0], [5.0, 1.0]])
    xq = jnp.array([0.0, 2.0, 4.0, 2.0])
    idx = jnp.array([0, 0, 0, 1])
    np.testing.assert_allclose(
        interp_extrap_rows(xq, idx, xp, rows), jnp.array([0.0, 4.0, 8.0, 3.0])
    )
