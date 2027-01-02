"""one-sided signal constraint for constrained kinetic decomposition"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

Real: TypeAlias = NDArray[np.float64]
# Manually tuned on the CarH simulations for the alternative signal test.
DEFAULT_SIGNAL_BUDGET: Final = 0.05
# Numerical tolerance for evaluating a root after recomputing the spectra.
ROOT_RTOL: Final = 1e-12
# A tiny reference can put the upper bracket many orders of magnitude
# above the root, even when the binding reflection is well measured.
_FLOAT: Final = np.finfo(float)
_ROOT_ITERATIONS: Final = _FLOAT.maxexp - _FLOAT.minexp + _FLOAT.nmant


class SignalConstraintError(ValueError):
    """The data do not define a residual scale or a valid signal constraint."""


def _profile_column(deficit: Real, reference: Real, *, limit: float, lower: float) -> float:
    """Find the smallest scale above lower satisfying one state's squared loss."""
    remaining = np.maximum(deficit - lower * reference, 0.0)
    if remaining @ remaining <= limit:
        return lower

    # A zero reference contributes at every scale. If the fixed part alone exceeds
    # the budget, return the best attainable finite scale for diagnostic scoring.
    active = remaining > 0
    fixed = remaining[active & (reference == 0)]
    target = limit - float(fixed @ fixed)
    adjustable = active & (reference > 0)
    if not adjustable.any():
        return lower
    values = deficit[adjustable]
    weights = reference[adjustable]
    with np.errstate(over="ignore"):
        upper = min(float(np.nextafter(np.max(values / weights), np.inf)), float(_FLOAT.max))
    if target <= 0:
        return upper

    def excess(scale: float) -> float:
        residual = np.maximum(values - scale * weights, 0.0)
        return float(residual @ residual) - target

    if excess(lower) <= 0:
        return lower
    with np.errstate(over="ignore"):
        if excess(upper) > 0:
            msg = "no finite reference scale can satisfy the signal constraint"
            raise SignalConstraintError(msg)
        return float(brentq(excess, lower, upper, xtol=_FLOAT.tiny, maxiter=_ROOT_ITERATIONS))


@dataclass(frozen=True)
class SignalConstraint:
    """Propagate row-specific residual scales through the fitted exponential basis.

    Parameters
    ----------
    row_scale
        One positive scale per selected row.
    basis_inverse
        Pseudoinverse of the common exponential basis.
    budget
        Maximum mean squared standardised deficit for each state.
    """

    row_scale: Real
    basis_inverse: Real
    budget: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.budget) or self.budget <= 0:
            msg = f"signal_budget must be positive and finite, got {self.budget}"
            raise SignalConstraintError(msg)
        if (
            self.row_scale.ndim != 1
            or not self.row_scale.size
            or not np.all(np.isfinite(self.row_scale) & (self.row_scale > 0))
        ):
            msg = "row scales must be a nonempty vector of positive finite values"
            raise SignalConstraintError(msg)

    @classmethod
    def from_fit(
        cls, residual: Real, basis: Real, *, pooled: float, budget: float
    ) -> SignalConstraint:
        """Estimate scales before comparing kinetic schemes.

        Parameters
        ----------
        residual
            Selected rows of the global fit residual.
        basis
            Matrix of fitted basis functions, including the constant.
        pooled
            Residual scale from the entire fit, or the supplied noise scale.
        budget
            Positive mean squared deficit allowed per state.

        Returns
        -------
        SignalConstraint
            The time basis and row scales shared by all kinetic schemes.

        Raises
        ------
        SignalConstraintError
            If the fit is saturated without a supplied scale or is rank deficient.
        """
        if residual.ndim != 2 or basis.ndim != 2 or residual.shape[1] != basis.shape[1]:
            msg = f"incompatible residual and basis shapes {residual.shape} and {basis.shape}"
            raise SignalConstraintError(msg)
        if not np.isfinite(pooled) or pooled <= 0:
            msg = f"provide a positive sigma when residual variance is undefined, got {pooled}"
            raise SignalConstraintError(msg)
        states, delays = basis.shape
        if np.linalg.matrix_rank(basis) < states:
            msg = "the fitted exponential basis is rank deficient"
            raise SignalConstraintError(msg)
        if delays == states:
            scale = np.full(len(residual), pooled)
        else:
            local = np.linalg.norm(residual, axis=1) / np.sqrt(delays - states)
            scale = np.maximum(local, pooled)
        return cls(scale, np.asarray(np.linalg.pinv(basis), dtype=np.float64), float(budget))

    def _widths(self, inverse: Real) -> Real:
        # With P = M B, the column norms of B^+ M^-1 equal sqrt(diag((P P^T)^-1)).
        return np.asarray(np.linalg.norm(self.basis_inverse @ inverse, axis=0), dtype=float)

    def excess(self, absolute: Real, inverse: Real) -> Real:
        """Return the positive excess in RMS units for each state.

        Parameters
        ----------
        absolute
            State signals relative to the physical floor on the selected rows.
        inverse
            Inverse of the kinetic transformation M.

        Returns
        -------
        ndarray
            One least-squares residual per state, zero inside the budget.
        """
        negative = np.minimum(absolute, 0.0) / self.row_scale[:, None]
        rms = np.linalg.norm(negative, axis=0) / (np.sqrt(len(absolute)) * self._widths(inverse))
        return np.asarray(np.maximum(rms - np.sqrt(self.budget), 0.0), dtype=float)

    def minimum_scale(self, signals: Real, reference: Real, inverse: Real) -> float:
        """Profile a single non-negative scale over all states.

        Parameters
        ----------
        signals
            Difference signals on the selected rows.
        reference
            Non-negative reference above the physical floor.
        inverse
            Inverse of the kinetic transformation M.

        Returns
        -------
        float
            Smallest common admissible scale. For irreducible zero-reference
            violations the scale is diagnostic only. Always check feasibility.
        """
        weights = reference / self.row_scale
        limits = self.budget * len(signals) * self._widths(inverse) ** 2
        alpha = 0.0
        for column, limit in zip(signals.T, limits, strict=True):
            alpha = _profile_column(
                -column / self.row_scale, weights, limit=float(limit), lower=alpha
            )
        return alpha
