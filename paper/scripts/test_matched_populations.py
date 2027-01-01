"""regression tests for propagation after matching fitted states"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from paper.scripts.matched_populations import InitialPopulationError, matched_populations

if TYPE_CHECKING:
    from paper.scripts.matched_populations import FloatArray


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_matched_populations_smoke(order: list[int], *, stored: bool) -> None:
    """Recover a single exponential in either labelling, including older saved fits."""
    # Propagating column zero after swapping the two states used to start in the product.
    matrix = np.array([[-1.0, 0.0], [1.0, 0.0]])
    times = np.array([1.0, 2.0, 3.0])
    reactant = np.exp(-times)
    run = {
        "K": matrix[np.ix_(order, order)],
        "t": times,
        "P": np.vstack((reactant, 1 - reactant))[order],
    }
    if stored:
        run["p0"] = np.array([1.0, 0.0])[order]
    delays = np.array([0.0, 0.5, 4.0])
    expected = np.vstack((np.exp(-delays), 1 - np.exp(-delays)))[order]
    result = matched_populations(run, delays)
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, expected, atol=1e-12)
    np.testing.assert_allclose(result.sum(axis=0), 1.0)


def test_reject_inconsistent_saved_vector() -> None:
    """Reject an initial vector that still uses the original state labelling."""
    run = {
        "K": np.zeros((2, 2)),
        "t": np.array([1.0]),
        "P": np.array([[0.0], [1.0]]),
        "p0": np.array([1.0, 0.0]),
    }
    with pytest.raises(InitialPopulationError, match="does not reproduce"):
        matched_populations(run, run["t"])


def test_reject_ambiguous_initial_state() -> None:
    """A trajectory sampled only after equilibration cannot establish the starting state."""
    run = {
        "K": np.array([[-1.0, 1.0], [1.0, -1.0]]),
        "t": np.array([100.0]),
        "P": np.array([[0.5], [0.5]]),
    }
    with pytest.raises(InitialPopulationError, match="unique starting state"):
        matched_populations(run, run["t"])


@pytest.mark.parametrize("delays", [np.array([np.nan]), np.array([[1.0]])])
def test_reject_invalid_delays(delays: FloatArray) -> None:
    """Reject non-finite or incorrectly shaped evaluation times."""
    run = {"K": np.zeros((2, 2)), "t": np.array([1.0]), "P": np.array([[0.0], [1.0]])}
    with pytest.raises(InitialPopulationError):
        matched_populations(run, delays)
