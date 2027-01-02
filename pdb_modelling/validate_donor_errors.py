"""compare simulated dark measurements with the experimental error donors."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Final, TypeAlias

import numpy as np

if TYPE_CHECKING:
    import gemmi
    from numpy.typing import NDArray

from .wilson.settings import (
    BANDS,
    DONOR_SEED_OFFSET,
    OUTER_QUANTILE,
    VALIDATION_REPLICATES,
)

_ERROR_MODEL: Final = import_module(".error_model", __package__)
_PERCENT: Final = 100.0
_DonorRow: TypeAlias = dict[str, str | float | int]


class DonorValidationError(ValueError):
    """A dark dataset or its transferred uncertainties are invalid."""


def _measure(
    *,
    intensity: NDArray[np.float64],
    inverse_d_squared: NDArray[np.float64],
    outer_shell: NDArray[np.bool_],
    donor: dict[str, object],
    seed: int,
) -> tuple[float, float, float]:
    # Follow the production path up to the intensity measurement. French-Wilson
    # conversion would hide the negative observations that we want to count.
    rng = np.random.default_rng(seed=seed)
    errors = _ERROR_MODEL.DonorErrors(intensity, inverse_d_squared, donor, rng)
    sigma = np.asarray(errors.sigma(intensity), dtype=np.float64)
    if not np.isfinite(sigma).all() or np.any(sigma <= 0):
        msg = f"Invalid transferred uncertainties for {donor['pdb']} at seed {seed}"
        raise DonorValidationError(msg)
    observed = intensity + sigma * rng.standard_normal(intensity.size)
    signal_to_noise = observed / sigma
    return (
        float(signal_to_noise.mean()),
        float(signal_to_noise[outer_shell].mean()),
        float(np.mean(observed < 0)),
    )


def donor_rows(
    *,
    resolution: float,
    model: str,
    indices: NDArray[np.int32] | NDArray[np.int64],
    dark_factors: NDArray[np.complex128],
    cell: gemmi.UnitCell,
) -> list[_DonorRow]:
    """Check donor error transfer on the supplied dark structure factors.

    Parameters
    ----------
    resolution
        Target high-resolution limit in angstroms.
    model
        Label of the B-factor model already applied to the dark structure.
    indices, dark_factors, cell
        Miller indices, corresponding complex structure factors and unit cell.

    Returns
    -------
    list of dict
        One row per donor. Simulated means and sample standard deviations are
        across independent dark measurements. Errors are signed, relative to
        the donor for mean I/sigma (%) and absolute for negative intensities
        (percentage points). Negative fractions are between zero and one.

    Raises
    ------
    DonorValidationError
        If the requested resolution, input dimensions, intensity scale or
        uncertainties are invalid.

    """
    if resolution not in BANDS:
        msg = f"No donor group for {resolution} Å. Available limits are {tuple(BANDS)} Å"
        raise DonorValidationError(msg)
    if indices.shape != (dark_factors.size, 3) or dark_factors.ndim != 1 or not dark_factors.size:
        msg = f"Incompatible dark factors {dark_factors.shape} and indices {indices.shape}"
        raise DonorValidationError(msg)
    intensity = np.abs(np.asarray(dark_factors, dtype=np.complex128)) ** 2
    if not np.isfinite(intensity).all() or not intensity.any():
        msg = f"Invalid dark intensities for {model} at {resolution} Å"
        raise DonorValidationError(msg)
    inverse_d_squared = np.asarray(_ERROR_MODEL.inv_d2(cell, indices), dtype=np.float64)
    if not np.isfinite(inverse_d_squared).all() or np.any(inverse_d_squared <= 0):
        msg = f"Invalid reciprocal spacings for {model} at {resolution} Å"
        raise DonorValidationError(msg)
    outer_shell = inverse_d_squared >= np.quantile(inverse_d_squared, OUTER_QUANTILE)
    donors: list[str] = _ERROR_MODEL.donors_for(resolution)
    rows: list[_DonorRow] = []
    for index, code in enumerate(donors):
        donor = _ERROR_MODEL.load_donor(code)
        # Sweep seeds cycle over donors. Pair each measurement across B models.
        trials = [
            _measure(
                intensity=intensity,
                inverse_d_squared=inverse_d_squared,
                outer_shell=outer_shell,
                donor=donor,
                seed=DONOR_SEED_OFFSET + index + len(donors) * replicate,
            )
            for replicate in range(VALIDATION_REPLICATES)
        ]
        overall, outer, negative = np.mean(trials, axis=0).tolist()
        overall_sd, outer_sd, negative_sd = np.std(trials, axis=0, ddof=1).tolist()
        rows.append(
            {
                "resolution": resolution,
                "model": model,
                "donor": code,
                "reflections": int(intensity.size),
                "replicates": VALIDATION_REPLICATES,
                "donor_isig": donor["i_over_sig"],
                "sim_isig": overall,
                "sim_isig_sd": overall_sd,
                "isig_error_pct": _PERCENT * (overall / donor["i_over_sig"] - 1),
                "donor_isig_outer": donor["i_over_sig_outer"],
                "sim_isig_outer": outer,
                "sim_isig_outer_sd": outer_sd,
                "outer_error_pct": _PERCENT * (outer / donor["i_over_sig_outer"] - 1),
                "donor_neg": donor["frac_neg"],
                "sim_neg": negative,
                "sim_neg_sd": negative_sd,
                "neg_error_pp": _PERCENT * (negative - donor["frac_neg"]),
            }
        )
    return rows
