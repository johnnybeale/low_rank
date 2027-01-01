"""cross-check dark validation against simulated donor measurements."""

from __future__ import annotations

from importlib import import_module

import gemmi
import numpy as np
import pytest

from pdb_modelling.validate_donor_errors import DonorValidationError, donor_rows
from pdb_modelling.wilson.settings import (
    DONOR_SEED_OFFSET,
    OUTER_QUANTILE,
    VALIDATION_REPLICATES,
)


def test_dark_measurements_smoke() -> None:
    """Reproduce observed statistics for one donor using the production observation path."""
    # Check for accidental rescaling or replacing noisy intensities with |F|².
    errors = import_module("pdb_modelling.error_model")
    cell = gemmi.UnitCell(33, 40, 55, 90, 90, 90)
    group = gemmi.SpaceGroup("P 21 21 21")
    indices = gemmi.make_miller_array(cell, group, 3.0)
    rng = np.random.default_rng(seed=4)
    factors = rng.normal(size=len(indices)) + 1j * rng.normal(size=len(indices))
    rows = donor_rows(
        resolution=3.0,
        model="uniform",
        indices=indices,
        dark_factors=factors,
        cell=cell,
    )
    assert [row["donor"] for row in rows] == ["5HIE", "4PUT", "1YVK"]
    reciprocal_squared = errors.inv_d2(cell, indices)
    outer = reciprocal_squared >= np.quantile(reciprocal_squared, OUTER_QUANTILE)
    centric = errors.centric_flags(indices, group)
    donor = errors.load_donor("4PUT")
    observed = []
    for replicate in range(VALIDATION_REPLICATES):
        source = np.random.default_rng(seed=DONOR_SEED_OFFSET + 1 + 3 * replicate)
        transfer = errors.DonorErrors(np.abs(factors) ** 2, reciprocal_squared, donor, source)
        _, _, _, noisy, sigma = errors.observe_donor(
            factors,
            transfer,
            source,
            reciprocal_squared,
            centric,
        )
        observed.append([(noisy / sigma).mean(), (noisy / sigma)[outer].mean(), (noisy < 0).mean()])
    keys = ("sim_isig", "sim_isig_outer", "sim_neg")
    np.testing.assert_allclose([float(rows[1][key]) for key in keys], np.mean(observed, axis=0))
    np.testing.assert_allclose(
        [float(rows[1][f"{key}_sd"]) for key in keys],
        np.std(observed, axis=0, ddof=1),
    )


@pytest.mark.parametrize("value", [np.nan, np.inf, 0.0])
def test_invalid_dark_scale(value: float) -> None:
    """Reject unusable data before they contaminate the transferred uncertainties."""
    with pytest.raises(DonorValidationError, match="dark intensities"):
        donor_rows(
            model="uniform",
            resolution=1.5,
            indices=np.ones((3, 3), dtype=np.int32),
            dark_factors=np.full(3, value, dtype=np.complex128),
            cell=gemmi.UnitCell(33, 40, 55, 90, 90, 90),
        )
