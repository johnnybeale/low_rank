"""numerical checks of the paired resolution calculations"""

from __future__ import annotations

import os
from importlib import import_module
from pathlib import Path

import gemmi
import numpy as np
import pytest

from pdb_modelling.wilson_kinetics.run import _Quadrature, si, sweep

analyse = import_module("analyse")


def test_native_mask_order() -> None:
    # Boolean selection traverses the mask in C order on a Fortran-ordered grid.
    (hkl, factors, cell, group), _ = sweep.diffraction_model(3.0, noise="donor")
    size = tuple(int(np.ceil(edge / 2) * 2) for edge in (cell.a, cell.b, cell.c))
    indices = si._cofactor_indices(size, tuple(cell.parameters))
    mask = analyse.make_masks(list(size), cell)["cofactor"]
    reference = analyse.to_map(hkl, factors[0], cell, group, list(size))[mask]
    asu = gemmi.ComplexAsuData(cell, group, hkl.astype(np.int32), factors[0].astype(np.complex64))
    grid = asu.transform_f_phi_to_map(exact_size=list(size))
    np.testing.assert_array_equal(np.asarray(grid).ravel(order="F")[indices], reference)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_common_draws(seed: int) -> None:
    # The two models should share the underlying random variates, even as sigma changes.
    draws = []
    for model in ("uniform", "proportional"):
        params = dict(n_delays=2, f=0.3, dmin=3.0, noise="donor", b_model=model)
        data = sweep.simulate_data(params, seed)
        assert data["extra"]["donor"] == sweep.em.donors_for(3.0)[seed]
        draws.append((data["It_obs"] - np.abs(data["Ft"]) ** 2) / data["sigI_t"])
    np.testing.assert_allclose(draws[0], draws[1], atol=1e-10, rtol=1e-10)


@pytest.mark.skipif("WILSON_QUADRATURE" not in os.environ, reason="optional macOS quadrature")
@pytest.mark.parametrize("model", ["uniform", "proportional"])
def test_fast_quadrature(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    """Compare complete noisy series, including the dark measurement and uncertainties."""
    params = dict(n_delays=28, f=0.3, dmin=3.0, noise="donor", b_model=model)
    reference = sweep.simulate_data(params, seed=0)
    fast = _Quadrature(Path(os.environ["WILSON_QUADRATURE"]))
    monkeypatch.setattr(sweep.em, "french_wilson", fast)
    result = sweep.simulate_data(params, seed=0)
    for key in ("Id_obs", "It_obs", "sigI_d", "sigI_t"):
        np.testing.assert_array_equal(result[key], reference[key])
    for key in ("Fd_obs", "Ft_obs", "sigF_t", "sigF_d"):
        error = np.linalg.norm(result[key] - reference[key]) / np.linalg.norm(reference[key])
        assert error < 1e-11
