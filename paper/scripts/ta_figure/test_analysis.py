"""regression tests for the transient absorption example"""

from __future__ import annotations

import numpy as np
import pytest

from . import Array, Factorisation, InvalidSpectraError, align, factorise
from .settings import RANK, STARTS, TABLES


def test_figure_one_smoke() -> None:
    """Reproduce the two fits to the noisy absolute spectra from Fig. 1(a)."""
    difference = np.loadtxt(TABLES / "fig1a_data_matrix.csv", delimiter=",", skiprows=1)[:, 1:]
    wavelengths = np.arange(400, 701)
    ground = np.exp(-0.5 * ((wavelengths - 500) / 40) ** 2)
    observed = difference + ground
    observed.setflags(write=False)
    assert np.any(observed < 0)

    fits = factorise(observed)
    assert isinstance(fits, Factorisation)
    assert fits.spectra.shape == (STARTS, len(wavelengths), RANK)
    assert np.all(fits.spectra >= 0) and np.all(fits.weights >= 0)

    # Clipping negative measurements before fitting changes the residuals on the original data.
    rms = np.sqrt(np.mean((fits.reconstruction() - observed) ** 2, axis=(1, 2)))
    np.testing.assert_allclose([rms.min(), rms.max()], [0.0098298655, 0.0098303464], rtol=1e-6)

    # Nearly equal fit errors can hide very different estimates of intermediate B.
    reference = np.exp(-0.5 * ((wavelengths[:, None] - [450, 530, 610]) / 30) ** 2)
    aligned = align(fits, reference)
    true_b = reference[:, 1]
    errors = np.linalg.norm(aligned[:, :, 1] - true_b, axis=1) / np.linalg.norm(true_b)
    np.testing.assert_allclose([errors.min(), errors.max()], [0.029435, 0.57654], rtol=1e-3)


def test_align_removes_scale_and_permutation() -> None:
    """Match components independently across starts without changing the fitted factors."""
    reference = np.diag([1.0, 2.0, 3.0])
    spectra = np.stack([reference[:, [2, 0, 1]], reference[:, [1, 2, 0]]]) * [2.0, 0.1, 5.0]
    fits = Factorisation(weights=np.ones((2, 4, RANK)), spectra=spectra)
    original = fits.reconstruction()
    np.testing.assert_allclose(align(fits, reference), np.stack([reference, reference]))
    np.testing.assert_allclose(fits.reconstruction(), original)


@pytest.mark.parametrize("observed", [np.ones(3), np.ones((3, 2)), np.full((3, 3), np.nan)])
def test_factorise_rejects_invalid_observations(observed: Array) -> None:
    with pytest.raises(InvalidSpectraError, match="finite matrix"):
        factorise(observed)


def test_factorise_requires_initialisations() -> None:
    with pytest.raises(InvalidSpectraError, match="positive start count"):
        factorise(np.eye(RANK), starts=0)


@pytest.mark.parametrize("reference", [np.eye(2), np.zeros((3, 3)), np.full((3, 3), np.inf)])
def test_align_rejects_invalid_reference(reference: Array) -> None:
    fits = Factorisation(weights=np.ones((1, 4, RANK)), spectra=np.eye(RANK)[None, :, :])
    with pytest.raises(InvalidSpectraError):
        align(fits, reference)
