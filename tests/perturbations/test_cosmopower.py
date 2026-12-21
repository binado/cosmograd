"""Physics checks specific to the CosmoPower backend."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cosmograd import EisensteinHu, FlatLCDM
from cosmograd.constants import C_KM_S
from cosmograd.perturbations._extrapolation import extrapolate_log_pk
from cosmograd.perturbations.cosmopower import CosmoPower
from cosmograd.perturbations.cosmopower._emulator import load_state

pytest.importorskip("cosmopower_jax")


@pytest.fixture
def cosmo() -> CosmoPower:
    return CosmoPower(
        FlatLCDM(H0=67.4, omega_m=0.315, omega_b=0.0493, n_s=0.965, ln10as=3.044)
    )


def test_background_and_pytree(cosmo: CosmoPower) -> None:
    bg = replace(cosmo.background, t_cmb=2.8)
    cosmo = replace(cosmo, background=bg)
    assert cosmo.background is bg
    np.testing.assert_array_equal(
        jax.tree_util.tree_leaves(cosmo),
        [
            bg.H0,
            bg.omega_m,
            bg.omega_b,
            bg.n_s,
            bg.ln10as,
            cosmo.c_min,
            cosmo.eta_0,
        ],
    )


@pytest.mark.parametrize("k", [1e-2, 1e-1, 1.0])
def test_growth_is_scale_independent(cosmo: CosmoPower, k: float) -> None:
    z = jnp.linspace(0.0, 4.0, 9)
    np.testing.assert_allclose(
        cosmo.growth_function(z, k=k), cosmo.growth_function(z), rtol=2e-3
    )


def _predict(cosmo: CosmoPower, probe: str, k: jax.Array, z: jax.Array) -> jax.Array:
    """``ln`` of CosmoPower-JAX's own prediction at one redshift."""
    from cosmopower_jax.cosmopower_jax import CosmoPowerJAX

    emulator = CosmoPowerJAX(probe=probe, verbose=False)
    bg = cosmo.background
    assert isinstance(bg, FlatLCDM)
    h = bg.hubble_constant * C_KM_S / 100
    inputs = {
        "omega_b": bg.omega_b * h**2,
        "omega_cdm": (bg.omega_m - bg.omega_b) * h**2,
        "h": h,
        "n_s": bg.n_s,
        "ln10^{10}A_s": bg.ln10as,
        "cmin": cosmo.c_min,
        "eta_0": cosmo.eta_0,
        "z": z,
    }
    x = jnp.stack([jnp.asarray(inputs[name]) for name in emulator.parameters])
    # A weakly typed input would run the network in float32.
    x = jnp.asarray(x, dtype=float)
    log_pk = jnp.log(emulator.predict(x))
    return jnp.interp(jnp.log(k), jnp.log(jnp.asarray(emulator.modes)), log_pk)


@pytest.mark.parametrize("extrapolate", [False, True])
@pytest.mark.parametrize("nonlinear", [False, True])
def test_matches_cosmopower_jax(
    cosmo: CosmoPower, nonlinear: bool, extrapolate: bool
) -> None:
    cosmo = replace(cosmo, nonlinear=nonlinear, extrapolate=extrapolate)
    k = jnp.geomspace(1e-6, 30.0, 40)
    z = jnp.asarray(0.7)

    def linear(k_: jax.Array, z_: jax.Array) -> jax.Array:
        return _predict(cosmo, "mpk_lin", k_, z_)

    if extrapolate:
        expected = extrapolate_log_pk(
            linear,
            cosmo.primordial_power_spectrum,
            k,
            z,
            cosmo.k_min,
            cosmo.k_max,
        )
    else:
        expected = linear(k, z)
    if nonlinear:
        expected = expected + _predict(cosmo, "mpk_boost", k, z)

    np.testing.assert_allclose(
        cosmo.matter_power_spectrum(k, z), jnp.exp(expected), rtol=1e-10
    )


@pytest.mark.parametrize("z", [0.0, 0.7, 3.0])
def test_growth_matches_cosmopower_jax(cosmo: CosmoPower, z: float) -> None:
    k = jnp.asarray(cosmo.k_growth)

    def log_pk(z_: jax.Array) -> jax.Array:
        return _predict(cosmo, "mpk_lin", k, z_)

    value, slope = jax.value_and_grad(log_pk)(jnp.asarray(z))
    np.testing.assert_allclose(
        cosmo.growth_function(z),
        jnp.exp(0.5 * (value - log_pk(jnp.asarray(0.0)))),
        rtol=1e-10,
    )
    np.testing.assert_allclose(cosmo.growth_rate(z), -0.5 * (1 + z) * slope, rtol=1e-10)


@pytest.mark.parametrize("z", [5.0, 8.0, 12.0, 100.0])
@pytest.mark.parametrize("extrapolate", [False, True])
def test_high_redshift_matches_eisenstein_hu_ratio(
    cosmo: CosmoPower, z: float, extrapolate: bool
) -> None:
    cosmo = replace(cosmo, extrapolate=extrapolate)
    k = jnp.geomspace(1e-3, 1.0, 5)
    eh = EisensteinHu(cosmo.background)
    actual = cosmo.linear_matter_power_spectrum(
        k, z
    ) / cosmo.linear_matter_power_spectrum(k, 5.0)
    expected = eh.linear_matter_power_spectrum(k, z) / eh.linear_matter_power_spectrum(
        k, 5.0
    )
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("z", [8.0, 12.0, 100.0])
def test_high_redshift_is_finite_and_jit_matches_eager(
    cosmo: CosmoPower, z: float
) -> None:
    cosmo = replace(cosmo, extrapolate=True)
    k = jnp.geomspace(1e-3, 1.0, 5)
    power = cosmo.linear_matter_power_spectrum(k, z)
    growth = cosmo.growth_function(z)
    rate = cosmo.growth_rate(z)
    assert jnp.all(jnp.isfinite(power))
    assert jnp.all(jnp.isfinite(growth))
    assert jnp.all(jnp.isfinite(rate))
    np.testing.assert_allclose(
        jax.jit(lambda c: c.linear_matter_power_spectrum(k, z))(cosmo), power
    )
    np.testing.assert_allclose(jax.jit(lambda c: c.growth_rate(z))(cosmo), rate)


@pytest.mark.parametrize("z", [8.0, 12.0, 100.0])
def test_growth_rate_matches_growth_derivative_above_emulator_range(
    cosmo: CosmoPower, z: float
) -> None:
    derivative = jax.grad(lambda z_: jnp.log(cosmo.growth_function(z_)))(z)
    np.testing.assert_allclose(cosmo.growth_rate(z), -(1 + z) * derivative, rtol=1e-6)


def test_weights_are_captured_once(cosmo: CosmoPower) -> None:
    cosmo = replace(cosmo, nonlinear=True)
    k = jnp.geomspace(1e-3, 1.0, 4)

    def captured_bytes(n_calls: int) -> int:
        def spectra(z: jax.Array) -> list[jax.Array]:
            return [cosmo.matter_power_spectrum(k, z + i) for i in range(n_calls)]

        return sum(c.nbytes for c in jax.make_jaxpr(spectra)(0.5).consts)

    assert captured_bytes(3) == captured_bytes(1)


def test_first_use_inside_jit(cosmo: CosmoPower) -> None:
    load_state.cache_clear()
    jitted = jax.jit(cosmo.matter_power_spectrum)(0.1, 0.5)
    np.testing.assert_allclose(cosmo.matter_power_spectrum(0.1, 0.5), jitted)
