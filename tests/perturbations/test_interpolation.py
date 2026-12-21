import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cosmograd.perturbations.baccoemu._spline import CubicSpline


@pytest.mark.parametrize("n", [2, 3, 4, 5, 12, 60])
@pytest.mark.parametrize("spacing", ["uniform", "geometric"])
def test_spline_matches_interpax(n: int, spacing: str) -> None:
    interpax = pytest.importorskip("interpax")
    xp = jnp.linspace(-1.0, 2.5, n)
    if spacing == "geometric":
        xp = -1.0 + 3.5 * (jnp.geomspace(1.0, 1e4, n) - 1.0) / (1e4 - 1.0)
    y = jnp.asarray(np.random.default_rng(1).normal(size=(3, n)))
    ref = interpax.CubicSpline(xp, y.T, axis=0, extrapolate=True, check=False)
    spline = CubicSpline(xp, y)

    lo, hi = xp[0], xp[-1]
    x = jnp.concatenate(
        [jnp.linspace(lo - 0.5 * (hi - lo), hi + 0.5 * (hi - lo), 200), xp]
    )
    got = spline(x[:, None])
    inside = (x >= lo) & (x <= hi)
    np.testing.assert_allclose(got[inside], ref(x[inside]), rtol=1e-9, atol=1e-9)
    below, above = x < lo, x > hi
    np.testing.assert_allclose(
        got[below], y[:, 0] + ref(lo, nu=1) * (x[below, None] - lo), rtol=1e-9
    )
    np.testing.assert_allclose(
        got[above], y[:, -1] + ref(hi, nu=1) * (x[above, None] - hi), rtol=1e-9
    )


@pytest.fixture(scope="module")
def batched() -> tuple[jax.Array, jax.Array]:
    xp = jnp.linspace(-1.0, 2.5, 8)
    y = jnp.asarray(np.random.default_rng(2).normal(size=(4, 8)))
    return xp, y


def test_outer_product_broadcasting(batched: tuple[jax.Array, jax.Array]) -> None:
    xp, y = batched
    x = jnp.linspace(xp[0] - 1.0, xp[-1] + 1.0, 15)
    got = CubicSpline(xp, y[:, None, :])(x)
    assert got.shape == (4, 15)
    for row in range(4):
        np.testing.assert_allclose(got[row], CubicSpline(xp, y[row])(x))


def test_paired_broadcasting(batched: tuple[jax.Array, jax.Array]) -> None:
    xp, y = batched
    x = jnp.linspace(xp[0], xp[-1], 4)
    got = CubicSpline(xp, y)(x)
    assert got.shape == (4,)
    for row in range(4):
        np.testing.assert_allclose(got[row], CubicSpline(xp, y[row])(x[row]))


def test_gradient_with_outer_product_broadcasting(
    batched: tuple[jax.Array, jax.Array],
) -> None:
    xp, y = batched
    x = jnp.linspace(xp[0] - 1.0, xp[-1] + 1.0, 15)

    def total(values: jax.Array) -> jax.Array:
        return CubicSpline(xp, values[:, None, :])(x).sum()

    def row_total(row: jax.Array) -> jax.Array:
        return CubicSpline(xp, row)(x).sum()

    got = jax.grad(total)(y)
    expected = jnp.stack([jax.grad(row_total)(row) for row in y])
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_unbatched_scalar_query() -> None:
    xp = jnp.array([0.0, 1.0, 2.0, 3.0])
    spline = CubicSpline(xp, 2 * xp + 1)
    np.testing.assert_allclose(spline(1.5), 4.0)
    np.testing.assert_allclose(spline(-1.0), -1.0)


def test_spline_reproduces_cubic_inside_range() -> None:
    xp = jnp.linspace(-1.0, 2.5, 8)

    def cubic(x: jax.Array) -> jax.Array:
        return 0.4 * x**3 - 1.2 * x**2 + 0.7 * x - 0.3

    xq = jnp.linspace(-1.0, 2.5, 50)
    np.testing.assert_allclose(
        CubicSpline(xp, cubic(xp))(xq), cubic(xq), rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize("edge_index", [0, -1], ids=["low", "high"])
def test_spline_is_c1_with_linear_tails(edge_index: int) -> None:
    xp = jnp.linspace(0.0, 3.0, 12)
    fp = jnp.sin(xp)
    edge = xp[edge_index]
    spline = CubicSpline(xp, fp)
    df = jax.grad(spline)

    eps = 1e-5
    vals = jnp.array([spline(edge - eps), spline(edge), spline(edge + eps)])
    derivs = jnp.array([df(edge - eps), df(edge), df(edge + eps)])
    np.testing.assert_allclose(vals, vals[1], atol=1e-4)
    np.testing.assert_allclose(derivs, derivs[1], atol=1e-4)

    far = edge - 2.0 if edge_index == 0 else edge + 2.0
    np.testing.assert_allclose(spline(far), fp[edge_index] + df(edge) * (far - edge))


def test_spline_with_two_knots_is_linear() -> None:
    xp = jnp.array([1.0, 3.0])
    y = jnp.array([[2.0, 6.0], [5.0, 1.0]])
    x = jnp.array([[0.0], [2.0], [4.0]])
    np.testing.assert_allclose(
        CubicSpline(xp, y)(x), [[0.0, 7.0], [4.0, 3.0], [8.0, -1.0]]
    )


def test_spline_passes_through_jit_and_tree_map(
    batched: tuple[jax.Array, jax.Array],
) -> None:
    xp, y = batched
    spline = CubicSpline(xp, y)
    x = jnp.linspace(xp[0] - 1.0, xp[-1] + 1.0, 4)
    np.testing.assert_allclose(jax.jit(lambda s, q: s(q))(spline, x), spline(x))
    emptied = jax.tree.map(lambda _: None, spline)
    assert jax.tree.leaves(emptied) == []
