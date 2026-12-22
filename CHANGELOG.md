# Changelog

## Unreleased

- `EisensteinHu` supports first derivatives at flatness with the early
  transfer shape held fixed. Growth now starts from the Mészáros mode at
  `a_initial=1e-5` by default. This also changes flat-model amplitudes.
  If you previously chose a late matter-era start, use the new default
  or choose an early epoch dominated by radiation and matter.

- CosmoPower linear power and growth above redshift 5 are now defined up to
  redshift 1e5 instead of returning NaN above the matter-domination redshift.
  The growth ratio now starts from radiation+matter initial conditions. See the
  `CosmoPower` docstring for the redshifts at which it is accurate.
- `linear_growth` accepts `initial="meszaros"` to start from the
  radiation+matter growing mode, so the solve can start in the radiation era.

## [0.3.3] - 2026-12-10

- CosmoPower evaluates its networks from one cached set of JAX arrays, so a
  compiled program holds a single copy of the weights however many times it
  evaluates them. Previously each traced evaluation captured another copy.

## [0.3.2] - 2026-11-22

- CosmoPower continues linear power and growth above redshift 5 using the
  background's linear-growth ODE, anchored to the emulator at redshift 5.
  Nonlinear power still uses the emulator prediction outside its training range.

## 0.3.1

- Relaxed the `numpy` requirement from `>=2.5.4` to `>2.0`. The package
  uses only long-stable numpy API, and `jax` already requires `numpy>=2.0`.

## 0.3.0

- Added opt-in `extrapolate=True` (and `extrapolation_slope_fraction`) to `CosmoPower` and
  `BaccoEmu`: the linear spectrum, and growth read off it, continue smoothly
  outside the emulator's k range, as `k P_R(k)` below `k_min` and with the
  measured log-log slope above `k_max`. Added `k_min`/`k_max` properties. Defaults are unchanged.

## 0.2.0

- Added `cosmograd.background.functional`: distances and the matter density as
  pure functions of a `hubble_parameter(params, z)` callable and any pytree of
  parameters. The native backgrounds now delegate to them.
- Added `GenericBackground`, a `Background` over such a callable and parameters
  in the caller's own layout (dict, named tuple, dataclass).
- `EisensteinHu`, `CosmoPower` and `BaccoEmu` now accept any `Background` of
  the expansion history they model. A `parameters` accessor supplies what the
  background cannot (baryon density, primordial parameters and, per backend,
  the CMB temperature or `w0` and `wa`), and defaults to reading the
  cosmology's attributes.
- `EisensteinHu` no longer removes radiation from the background for growth.
  The growth ODE starts at `a_initial`, by default where the matter fraction
  peaks (`matter_domination_scale_factor`), and growth is the scale factor
  before that. Power spectra shift by about 0.1%.
- `linear_growth` accepts a traced `a_initial`.

## 0.1.1

- Simplified the README and added this changelog.

## 0.1.0

- Initial release of differentiable cosmology models in JAX.
- Added flat and curved LCDM and w0waCDM backgrounds, distances and growth.
- Added Eisenstein–Hu, CosmoPower and bacco matter power spectrum backends.
- Added Planck cosmologies and comparisons against independent implementations.
