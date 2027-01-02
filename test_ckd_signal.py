"""regression tests for the one-sided CKD signal constraint"""

from __future__ import annotations

import numpy as np
import pytest

import datasets
import lowrank
import resolve
from ckd_signal import DEFAULT_SIGNAL_BUDGET, SignalConstraint, SignalConstraintError
from validation.ckd import ta


def test_signal_constraint_smoke() -> None:
    # Verify propagation against the population matrix directly, including
    # a poorly fitted row and a row whose scale is set by the pooled fit.
    basis = np.array([[1.0, 0.5, 0.25, 0.1], [1.0, 1.0, 1.0, 1.0]])
    residual = np.array([[3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    model = np.array([[1.0, 0.0], [-1.0, 1.0]])
    constraint = SignalConstraint.from_fit(residual, basis, pooled=0.2, budget=0.5)
    np.testing.assert_allclose(constraint.row_scale, [5 / np.sqrt(2), 0.2])
    populations = model @ basis
    width = np.sqrt(np.diag(np.linalg.inv(populations @ populations.T)))
    signal = np.array([[-1.0, 2.0], [-0.6, -0.01]])
    scaled = np.minimum(signal, 0) / (constraint.row_scale[:, None] * width)
    expected = np.maximum(np.sqrt(np.mean(scaled**2, axis=0)) - np.sqrt(0.5), 0)
    np.testing.assert_allclose(constraint.excess(signal, np.linalg.inv(model)), expected)


@pytest.mark.parametrize("factor", [1e-5, 1.0, 1e5])
def test_profile_uses_weak_reference_and_preserves_units(factor: float) -> None:
    # The old 0.1% cut-off ignored the only row binding the common scale.
    constraint = SignalConstraint(factor * np.ones(2), np.eye(2), 0.5)
    reference = factor * np.array([1.0, 1e-4])
    signals = factor * np.array([[-1.4, 5.0], [0.0, -1.0002]])
    alpha = constraint.minimum_scale(signals, reference, np.eye(2))
    np.testing.assert_allclose(alpha, 2.0, rtol=1e-10)
    # An average over all states would incorrectly allow a smaller value.
    assert constraint.excess(signals + 1.99 * reference[:, None], np.eye(2))[1] > 0


def test_zero_reference_remains_in_loss() -> None:
    constraint = SignalConstraint(np.ones(2), np.eye(1), 0.5)
    reference = np.array([0.0, 1.0])
    signal = np.array([[-0.6], [-1.0]])
    np.testing.assert_allclose(constraint.minimum_scale(signal, reference, np.eye(1)), 0.2)
    impossible = np.array([[-1.01], [-1.0]])
    alpha = constraint.minimum_scale(impossible, reference, np.eye(1))
    assert np.isfinite(alpha)
    assert constraint.excess(impossible + alpha * reference[:, None], np.eye(1))[0] > 0
    assert np.isclose(constraint.minimum_scale(-signal, reference, np.eye(1)), 0)


@pytest.mark.parametrize("budget", [0.0, -0.1, np.nan, np.inf])
def test_invalid_budget(budget: float) -> None:
    with pytest.raises(SignalConstraintError, match="signal_budget"):
        SignalConstraint.from_fit(np.zeros((2, 2)), np.eye(2), pooled=1.0, budget=budget)


def test_saturated_fit_needs_supplied_uncertainty() -> None:
    # With T = n an exact interpolation contains no noise information.
    with pytest.raises(SignalConstraintError, match="supply sigma"):
        resolve.KineticSpace(np.ones((10, 3)), np.arange(3), 3, signal_budget=0.5)
    supplied = SignalConstraint.from_fit(np.zeros((10, 3)), np.eye(3), pooled=0.1, budget=0.5)
    np.testing.assert_allclose(supplied.row_scale, 0.1)


@pytest.mark.parametrize("fixed,budget", [(None, DEFAULT_SIGNAL_BUDGET), (None, 0.5), (1.0, 0.5)])
def test_continuous_solutions_obey_signal_budget(fixed: float | None, budget: float) -> None:
    # Float32 density grids used to round the alpha * reference product
    # differently when profiling and scoring the very same candidate.
    data, truth = datasets.d1_linear3(ground=(500, 40, 1.0))
    reference = lowrank.gaussian_spectra(truth["wl"], [500], 40, 1.0)[:, 0].astype(np.float32)
    fit = resolve.resolve(
        data,
        truth["t"],
        n=3,
        p0=truth["p0"],
        g=reference,
        n_random=2,
        seed=0,
        alpha_fixed=fixed,
        signal_budget=budget,
        max_rows=200,
    )
    space = fit["space"]
    assert space.g.dtype == np.float64
    assert fit["n_feasible_candidates"] > 0
    assert any(s["kind"] == "sparse" for s in fit["solutions"])
    for solution in fit["solutions"]:
        if fixed is not None:
            np.testing.assert_allclose(solution["alpha"], fixed)
        amplitudes = solution["A_abs"][space.rows]
        widths = space.signal.row_scale[:, None] * np.linalg.norm(
            np.linalg.pinv(solution["P"]), axis=0
        )
        loss = np.mean((np.minimum(amplitudes, 0) / widths) ** 2, axis=0)
        assert loss.max() <= budget + 1e-10
    if fixed is None:
        theta = space.theta_of(fit["solutions"][0]["M"])
        minimum = space.min_alpha(theta)
        assert minimum > 0
        # The old total-penalty threshold must not relax the new signal bound.
        assert space.infeasibility(theta, minimum) < resolve.FEAS_TOL
        assert space.infeasibility(theta, minimum * 0.99999) >= resolve.FEAS_TOL


def test_carh_tolerance_excludes_fixed_scale_ta(monkeypatch: pytest.MonkeyPatch) -> None:
    # A least-infeasible fallback must not be reported as a preferred kinetic scheme.
    monkeypatch.setattr(ta, "RANDOM_STARTS", 0)
    result = ta._compare()
    assert not result["legacy"]["fallback"]
    alternative = result["consolidated"]
    np.testing.assert_allclose(alternative["signal_budget"], 0.05)
    assert alternative["fallback"]
    assert alternative["preferred_rates_per_ps"] is None
    assert alternative["sampled_reverse_range_per_ps"] is None
    assert all(not scheme["feasible"] for scheme in alternative["checked_schemes"])


@pytest.mark.parametrize("weak", [1e-40, 1e-320])
def test_tiny_reference_does_not_control_root_precision(weak: float) -> None:
    # A non-binding row can make the initial upper bracket overflow.
    constraint = SignalConstraint(np.ones(2), np.eye(1), 0.5)
    signal = np.array([[-2.0], [-0.1]])
    scale = constraint.minimum_scale(signal, np.array([1.0, weak]), np.eye(1))
    np.testing.assert_allclose(scale, 2 - np.sqrt(1 - 0.1**2), rtol=1e-12)


def test_invalid_scales_and_singular_basis() -> None:
    with pytest.raises(SignalConstraintError, match="rank deficient"):
        SignalConstraint.from_fit(np.eye(2), np.ones((2, 2)), pooled=1, budget=0.5)
    with pytest.raises(SignalConstraintError, match="positive sigma"):
        SignalConstraint.from_fit(np.eye(2), np.eye(2), pooled=0, budget=0.5)
    with pytest.raises(SignalConstraintError, match="row scales"):
        SignalConstraint(np.array([np.nan]), np.eye(1), 0.5)
    with pytest.raises(SignalConstraintError, match="shapes"):
        SignalConstraint.from_fit(np.eye(3), np.eye(2), pooled=1, budget=0.5)
    with pytest.raises(SignalConstraintError, match="non-negative"):
        resolve.KineticSpace(np.ones((3, 6)), np.arange(6), 2, g=-np.ones(3), signal_budget=0.5)


def test_impossible_zero_reference_is_flagged() -> None:
    # No amount of reference scaling can restore a missing dark intensity.
    data, truth = datasets.d1_linear3()
    fit = resolve.resolve(
        data - 2.0,
        truth["t"],
        n=3,
        p0=truth["p0"],
        g=np.zeros(len(data)),
        n_random=0,
        signal_budget=0.5,
    )
    assert fit["n_feasible_candidates"] == 0
    assert not fit["feasible"]
    assert [s["kind"] for s in fit["solutions"]] == ["least-infeasible"]
    assert np.isfinite(fit["alpha"])


def test_absolute_data_have_no_reference_scale() -> None:
    data, truth = datasets.d1_linear3()
    fit = resolve.resolve(data, truth["t"], n=3, p0=truth["p0"], n_random=0, signal_budget=0.5)
    assert fit["n_feasible_candidates"] > 0
    assert np.isclose(fit["alpha"], 0)
    np.testing.assert_allclose(fit["A_abs"], fit["A"])
