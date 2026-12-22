"""Independent growth solutions and JAX transformations for the ODE solver."""

import inspect
import os
import subprocess
import sys
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.typing import ArrayLike
from jaxtyping import Float, Real

from cosmograd import FlatLCDM
from cosmograd.perturbations import linear_growth, matter_domination_scale_factor

from ..background.reference import EinsteinDeSitter, camb_results


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["H0", "omega_m", "omega_b", "n_s", "ln10as", "w"],
    meta_fields=["t_cmb", "n_eff"],
)
@dataclass(frozen=True)
class SmoothWCDM(FlatLCDM):
    """Physical flat background with constant-w, smooth dark energy."""

    w: Real[ArrayLike, "..."] = -1.0

    def efunc(self, z: Real[ArrayLike, "*shape"]) -> Float[Array, "*shape"]:
        zp1 = 1 + jnp.asarray(z)
        return jnp.sqrt(
            self.omega_m * zp1**3
            + self.omega_r * zp1**4
            + self.omega_de * zp1 ** (3 * (1 + self.w))
        )


@pytest.fixture(params=[-1.0, -1 / 3], ids=["lambda", "curvature-like"])
def smooth_background(request: pytest.FixtureRequest) -> SmoothWCDM:
    # w=-1/3 has the same H(a) and growth as a matter-plus-curvature universe.
    return SmoothWCDM(H0=70.0, omega_m=0.3, t_cmb=0.0, w=request.param)


def test_heath_integral(smooth_background: SmoothWCDM) -> None:
    """The independent Heath integral applies for matter + Λ or curvature."""
    bg = smooth_background
    z = np.array([[3.0, 0.0], [0.5, 3.0]])
    nodes, weights = np.polynomial.legendre.leggauss(128)
    u, weights = (nodes + 1) / 2, weights / 2
    a = 1 / (1 + z)
    ap = a[..., None] * u**2
    integral = (
        2
        * a
        * np.sum(weights * u / (ap * np.asarray(bg.efunc(1 / ap - 1))) ** 3, axis=-1)
    )
    e = np.asarray(bg.efunc(z))
    d_md = 2.5 * bg.omega_m * e * integral
    dlnh = -(
        3 * bg.omega_m * a**-3 + 3 * (1 + bg.w) * bg.omega_de * a ** (-3 * (1 + bg.w))
    ) / (2 * e**2)
    f = dlnh + 1 / (a**2 * e**3 * integral)
    d, rate = linear_growth(bg, z, a_initial=1e-5)
    np.testing.assert_allclose(d, d_md / d_md[0, 1], rtol=1e-6)
    np.testing.assert_allclose(rate, f, rtol=1e-6)
    raw, _ = linear_growth(bg, z, a_initial=1e-5, normalize=False)
    # Finite initial curvature gives an O(a_initial) amplitude error.
    np.testing.assert_allclose(raw, d_md, rtol=1e-4)


@pytest.mark.parametrize("z", [0.0, 0.5, 10.0, 999.0])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize(
    "bg",
    [FlatLCDM(H0=70.0, omega_m=1.0, t_cmb=0.0), EinsteinDeSitter(H0=70.0)],
    ids=["flat-lcdm", "closed-form"],
)
def test_einstein_de_sitter(bg: Any, z: float, normalize: bool) -> None:
    d, f = linear_growth(bg, z, normalize=normalize)
    np.testing.assert_allclose(d, 1 / (1 + z), rtol=1e-7)
    np.testing.assert_allclose(f, 1.0, rtol=1e-7)


def test_jit_and_cosmology_vmap(smooth_background: SmoothWCDM) -> None:
    bg = smooth_background
    z = jnp.array([2.0, 0.0, 0.5])
    expected = linear_growth(bg, z)
    np.testing.assert_allclose(jax.jit(linear_growth)(bg, z), expected)
    second = replace(bg, omega_m=0.4)
    batch = jax.tree.map(lambda a, b: jnp.stack([a, b]), bg, second)
    actual = jax.jit(jax.vmap(linear_growth, in_axes=(0, None)))(batch, z)
    np.testing.assert_allclose(
        actual,
        jnp.stack([jnp.array(expected), jnp.array(linear_growth(second, z))], axis=1),
    )


def test_parameter_autodiff() -> None:
    bg = SmoothWCDM(H0=70.0, omega_m=0.3, t_cmb=0.0, w=-0.8)
    forward = jax.jit(jax.jacfwd(lambda b: linear_growth(b, 1.0)[0]))(bg)
    reverse = jax.jit(jax.grad(lambda b: linear_growth(b, 1.0)[0]))(bg)
    np.testing.assert_allclose(
        jax.tree.leaves(forward), jax.tree.leaves(reverse), atol=1e-8
    )
    assert jnp.isfinite(forward.w) & (forward.w != 0)
    assert jnp.isfinite(forward.omega_m) & (forward.omega_m != 0)


@pytest.mark.parametrize("z", [0.0, 0.5, 3.0, 10.0])
def test_growth_rate_derivative(smooth_background: SmoothWCDM, z: float) -> None:
    bg = smooth_background
    derivative = jax.grad(lambda z_: jnp.log(linear_growth(bg, z_)[0]))(z)
    _, f = linear_growth(bg, z)
    np.testing.assert_allclose(f, -(1 + z) * derivative, rtol=1e-6)


def test_meszaros_matches_matter_initialization_without_radiation() -> None:
    bg = FlatLCDM(H0=70.0, omega_m=0.3, t_cmb=0.0)
    z = jnp.array([0.0, 1.0, 10.0, 100.0])
    matter_d, matter_f = linear_growth(bg, z)
    meszaros_d, meszaros_f = linear_growth(bg, z, initial="meszaros")
    np.testing.assert_allclose(meszaros_d, matter_d, rtol=1e-7)
    np.testing.assert_allclose(meszaros_f, matter_f, rtol=1e-7)


@pytest.mark.parametrize("z", [0.0, 100.0, 3000.0, 10000.0])
def test_meszaros_matches_matter_radiation_solution(z: float) -> None:
    """Without curvature or dark energy, D is proportional to 1 + 3y/2 exactly."""
    omega_r = FlatLCDM(H0=67.36, omega_m=0.3).omega_r
    bg = FlatLCDM(H0=67.36, omega_m=float(1 - omega_r))

    def y(a: float) -> Array:
        return bg.omega_m * a / bg.omega_r

    a_initial = 1e-5
    d, f = linear_growth(
        bg, z, a_initial=a_initial, initial="meszaros", normalize=False
    )
    y_z = y(1 / (1 + z))
    np.testing.assert_allclose(
        d, a_initial * (1 + 1.5 * y_z) / (1 + 1.5 * y(a_initial)), rtol=1e-6
    )
    np.testing.assert_allclose(f, 3 * y_z / (2 + 3 * y_z), rtol=1e-6)


def test_unknown_initial_conditions_raise() -> None:
    # The runtime type checker rejects the literal before the function can.
    unchecked = inspect.unwrap(linear_growth)
    with pytest.raises(ValueError, match="unknown initial conditions"):
        unchecked(FlatLCDM(H0=70.0, omega_m=0.3), 1.0, initial="mezaros")


@pytest.mark.parametrize("z", [20.0, 500.0, 5000.0])
def test_meszaros_growth_rate_matches_derivative(z: float) -> None:
    bg = FlatLCDM(H0=67.36, omega_m=0.3153)

    def growth(z_: Array) -> Array:
        return linear_growth(bg, z_, a_initial=1e-5, initial="meszaros")[0]

    derivative = jax.grad(lambda z_: jnp.log(growth(z_)))(z)
    _, f = linear_growth(bg, z, a_initial=1e-5, initial="meszaros")
    np.testing.assert_allclose(f, -(1 + z) * derivative, rtol=1e-5)


def test_meszaros_jit_vmap_and_parameter_gradient() -> None:
    bg = FlatLCDM(H0=67.0, omega_m=0.31, omega_b=0.049, n_s=0.965, ln10as=3.044)
    z = jnp.array([0.0, 20.0, 1000.0])

    def growth(background: Any) -> Any:
        return linear_growth(background, z, a_initial=1e-5, initial="meszaros")

    expected = growth(bg)
    jitted = jax.jit(growth)(bg)
    np.testing.assert_allclose(jitted[0], expected[0])
    np.testing.assert_allclose(jitted[1], expected[1])

    second = replace(bg, omega_m=bg.omega_m + 0.01)
    second_result = growth(second)
    batch = jax.tree.map(lambda a, b: jnp.stack([a, b]), bg, second)
    actual = jax.jit(jax.vmap(growth))(batch)
    np.testing.assert_allclose(actual[0], jnp.stack([expected[0], second_result[0]]))
    np.testing.assert_allclose(actual[1], jnp.stack([expected[1], second_result[1]]))

    gradient = jax.jit(
        jax.grad(
            lambda b: jnp.log(
                linear_growth(b, 1000.0, a_initial=1e-5, initial="meszaros")[0]
            )
        )
    )(bg)
    assert jnp.isfinite(gradient.H0) & (gradient.H0 != 0)
    assert jnp.isfinite(gradient.omega_m) & (gradient.omega_m != 0)


@pytest.mark.slow
@pytest.mark.parametrize("z", [20.0, 50.0, 100.0])
def test_meszaros_growth_ratio_matches_camb(z: float) -> None:
    pytest.importorskip("camb")
    bg = FlatLCDM(H0=67.36, omega_m=0.3153, omega_b=0.0493, n_s=0.9649, ln10as=3.044)
    results = camb_results(bg, power=True, kmax=2.0, zs=(5.0, z))
    power = results.get_matter_power_interpolator(
        nonlinear=False, hubble_units=False, k_hunit=False
    )
    k = 0.1
    expected = power.P(z, k) / power.P(5.0, k)
    d, _ = linear_growth(bg, jnp.array([5.0, z]), a_initial=1e-5, initial="meszaros")
    np.testing.assert_allclose((d[1] / d[0]) ** 2, expected, rtol=1e-2)


def test_default_jax_precision() -> None:
    """The library must also work with JAX's default float32 precision."""
    code = """
import jax
import numpy as np
from cosmograd import EisensteinHu, FlatLCDM
from cosmograd.perturbations import linear_growth

assert not jax.config.jax_enable_x64
bg = FlatLCDM(H0=70.0, omega_m=1.0, t_cmb=0.0)
d, f = linear_growth(bg, np.array([0.0, 1.0, 10.0]))
np.testing.assert_allclose(d, [1.0, 0.5, 1 / 11], rtol=1e-4)
np.testing.assert_allclose(f, 1.0, rtol=1e-4)
eh = EisensteinHu(
    FlatLCDM(H0=67.36, omega_m=0.3153, omega_b=0.0493, n_s=0.9649, ln10as=3.044)
)
assert 0 < eh.growth_function(1.0) < 1
assert np.isfinite(eh.matter_power_spectrum(0.1, 1.0))
assert not jax.config.jax_enable_x64
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env=os.environ | {"JAX_ENABLE_X64": "0"},
    )


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_matter_domination_scale_factor_is_where_matter_fraction_peaks(
    factor: float,
) -> None:
    background = FlatLCDM(H0=70.0, omega_m=0.3)
    a = matter_domination_scale_factor(background)
    fraction = background.matter_density_parameter(1 / a - 1)
    assert fraction > background.matter_density_parameter(1 / (factor * a) - 1)


def test_matter_domination_scale_factor_is_earliest_without_radiation() -> None:
    background = FlatLCDM(H0=70.0, omega_m=0.3, t_cmb=0.0)
    np.testing.assert_allclose(
        matter_domination_scale_factor(background, a_min=1e-2), 1e-2
    )
