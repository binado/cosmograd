"""Loading the CosmoPower-JAX networks and evaluating them.

The arrays are loaded on first use and cached, so they enter traced code as
constants, never as pytree leaves.
"""

import importlib
import math
from functools import cache
from types import ModuleType
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.nn import sigmoid

__all__ = [
    "Network",
    "State",
    "forward",
    "load_cosmopower",
    "load_emulator",
    "load_state",
]


def load_cosmopower() -> ModuleType:
    """Import ``cosmopower_jax`` on first use.

    Returns
    -------
    ModuleType
        The ``cosmopower_jax`` module.

    Raises
    ------
    ImportError
        If the ``cosmopower`` extra is not installed.
    """
    try:
        return importlib.import_module("cosmopower_jax")
    except ImportError as err:
        raise ImportError(
            "'cosmopower_jax' is required for this backend. "
            "Install it with `pip install 'cosmograd[cosmopower]'`."
        ) from err


@cache
def load_emulator(probe: str) -> Any:
    """Load and cache one pre-trained CosmoPower-JAX network.

    Parameters
    ----------
    probe : str
        Probe name understood by ``cosmopower_jax``, e.g. ``"mpk_lin"``.

    Returns
    -------
    cosmopower_jax.cosmopower_jax.CosmoPowerJAX
        The emulator.
    """
    load_cosmopower()
    module = importlib.import_module("cosmopower_jax.cosmopower_jax")
    return module.CosmoPowerJAX(probe=probe, verbose=False)


class Network(NamedTuple):
    """Arrays of one network predicting the base-10 log of a spectrum."""

    layers: tuple[tuple[Array, Array], ...]
    """``(weight, bias)`` of each layer, the weight transposed to (in, out)."""
    activations: tuple[tuple[Array, Array], ...]
    """``(alpha, beta)`` of each hidden layer."""
    param_mean: Array
    param_std: Array
    feature_mean: Array
    feature_std: Array


class State(NamedTuple):
    linear: Network
    boost: Network
    log_modes: Array
    """Natural log of the wavenumbers in 1/Mpc, shared by both networks."""


def _build_network(probe: str) -> Network:
    emulator = load_emulator(probe)
    assert emulator.log, f"{probe!r} is expected to predict a log spectrum"
    *hidden, (weight, bias) = emulator.weights
    # CosmoPower-JAX adds only the last element of the output layer's bias to
    # its own pre-trained probes.
    layers = [*hidden, (weight, bias[-1])]
    return Network(
        layers=tuple((jnp.asarray(w.T), jnp.asarray(b)) for w, b in layers),
        activations=tuple(
            (jnp.asarray(alpha), jnp.asarray(beta))
            for alpha, beta in emulator.hyper_params[: len(hidden)]
        ),
        param_mean=jnp.asarray(emulator.param_train_mean),
        param_std=jnp.asarray(emulator.param_train_std),
        feature_mean=jnp.asarray(emulator.feature_train_mean),
        feature_std=jnp.asarray(emulator.feature_train_std),
    )


@cache
def load_state() -> State:
    """Build the arrays of both networks once, at the precision then in force.

    JAX embeds each distinct array object a traced function closes over, so
    every evaluation must use these same objects to keep one copy of the
    weights per compiled program.
    """
    # The first call may come from inside a transformation; caching its
    # tracers would break every later call.
    with jax.ensure_compile_time_eval():
        return State(
            linear=_build_network("mpk_lin"),
            boost=_build_network("mpk_boost"),
            log_modes=jnp.log(jnp.asarray(load_emulator("mpk_lin").modes)),
        )


def forward(network: Network, x: Array) -> Array:
    """Natural log of the network's spectrum for inputs of shape ``(n, n_params)``."""
    x = (x - network.param_mean) / network.param_std
    for (weight, bias), (alpha, beta) in zip(
        network.layers[:-1], network.activations, strict=True
    ):
        x = jnp.dot(x, weight) + bias
        x = (beta + sigmoid(alpha * x) * (1 - beta)) * x
    weight, bias = network.layers[-1]
    log10 = (jnp.dot(x, weight) + bias) * network.feature_std + network.feature_mean
    return math.log(10) * log10
