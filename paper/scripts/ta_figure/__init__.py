"""non-negative factorisation of the absolute spectra in figure 1"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize  # type: ignore[import-untyped]  # SciPy ships without stubs.

from .settings import (
    GRADIENT_TOLERANCE,
    HISTORY_SIZE,
    MAX_ITERATIONS,
    PROJECTED_GRADIENT_LIMIT,
    RANK,
    SEED,
    STARTS,
)

Array: TypeAlias = NDArray[np.float64]


class InvalidSpectraError(ValueError):
    """The data are incompatible with the three-state simulation."""


class FitError(RuntimeError):
    """An NMF fit failed to converge or lost a component."""


@dataclass(frozen=True)
class Factorisation:
    """One pair of factors per start, with components along the last axis."""

    weights: Array
    spectra: Array

    def reconstruction(self) -> Array:
        """Return the reconstructed delay-by-wavelength arrays for all starts."""
        return self.weights @ self.spectra.swapaxes(1, 2)


def _fit(observed: Array, initial: Array) -> Array:
    delays = len(observed)

    def loss(parameters: Array) -> tuple[float, Array]:
        factors = parameters.reshape(-1, RANK)
        weights, spectra = factors[:delays], factors[delays:]
        residual = weights @ spectra.T - observed
        gradient = np.vstack((residual @ spectra, residual.T @ weights))
        return float(np.sum(residual**2)) / 2, gradient.ravel()

    result = minimize(
        loss,
        initial,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0, None)] * initial.size,
        options={
            "maxiter": MAX_ITERATIONS,
            "maxcor": HISTORY_SIZE,
            "gtol": GRADIENT_TOLERANCE,
            "ftol": np.finfo(float).eps,
        },
    )
    # Relative changes in the loss can be small even as one spectrum drifts.
    projected = np.where(result.x > 0, result.jac, np.minimum(0, result.jac))
    maximum = float(np.max(np.abs(projected)))
    if not result.success or not maximum < PROJECTED_GRADIENT_LIMIT:
        msg = f"Unreliable NMF fit ({result.message}), maximum projected gradient {maximum}"
        raise FitError(msg)
    return np.asarray(result.x, dtype=np.float64).reshape(-1, RANK)


def factorise(observed: Array, *, starts: int = STARTS, seed: int = SEED) -> Factorisation:
    """Fit non-negative factors by bounded least squares from random starts.

    Parameters
    ----------
    observed
        Absolute absorbances (delays by wavelengths), including negative noise.
    starts, seed
        Number of independent initialisations and random seed.

    Returns
    -------
    Factorisation
        Non-negative weights and spectra, with no population-sum constraint.

    Raises
    ------
    InvalidSpectraError
        For non-finite or undersized inputs or an invalid start count.
    FitError
        If any fit fails to converge or loses a spectral component.
    """
    if observed.ndim != 2 or min(observed.shape) < RANK or not np.isfinite(observed).all():
        msg = (
            f"Expected a finite matrix with at least {RANK} rows and columns, got {observed.shape}"
        )
        raise InvalidSpectraError(msg)
    if starts < 1:
        msg = f"Expected a positive start count, got {starts}"
        raise InvalidSpectraError(msg)
    generator = np.random.default_rng(seed=seed)
    guesses = generator.random((starts, RANK * sum(observed.shape)))
    factors = np.stack([_fit(observed, guess) for guess in guesses])
    spectra = factors[:, len(observed) :]
    if np.any(np.linalg.norm(spectra, axis=1) == 0):
        msg = "A spectral component vanished during fitting"
        raise FitError(msg)
    return Factorisation(factors[:, : len(observed)], spectra)


def align(fits: Factorisation, reference: Array) -> Array:
    """Match and rescale each fitted spectrum for comparison after fitting.

    Parameters
    ----------
    fits
        Fitted factors from all starts.
    reference
        True absolute spectra (wavelengths by states).

    Returns
    -------
    numpy.ndarray
        Spectra matched by maximum total cosine similarity and rescaled by
        least squares, indexed by start, wavelength and state.

    Raises
    ------
    InvalidSpectraError
        For incompatible or degenerate reference spectra.
    """
    if reference.shape != fits.spectra.shape[1:] or not np.isfinite(reference).all():
        msg = f"Expected finite spectra of shape {fits.spectra.shape[1:]}, got {reference.shape}"
        raise InvalidSpectraError(msg)
    norms = np.linalg.norm(reference, axis=0)
    if np.any(norms == 0):
        msg = f"Cannot align zero reference spectra at indices {np.flatnonzero(norms == 0)}"
        raise InvalidSpectraError(msg)
    unit = fits.spectra / np.linalg.norm(fits.spectra, axis=1, keepdims=True)
    similarities = unit.swapaxes(1, 2) @ (reference / norms)
    orders = np.array(list(permutations(range(RANK))))
    scores = similarities[:, orders, np.arange(RANK)].sum(axis=2)
    best = orders[np.argmax(scores, axis=1)]
    matched = np.take_along_axis(unit, best[:, None, :], axis=2)
    return matched * np.sum(matched * reference, axis=1, keepdims=True)
