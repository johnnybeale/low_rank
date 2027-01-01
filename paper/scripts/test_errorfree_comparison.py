"""check the plotted Figure S1 values against the individual fits"""

from __future__ import annotations

import json

import numpy as np
import pytest

from paper.scripts import errorfree_comparison as comparison


@pytest.mark.parametrize(
    ("panel", "floor", "metric"),
    [
        (0, 0.0, "lifetime_err_pct"),
        (1, 0.05, "lifetime_err_pct"),
        (2, 0.0, "wrong_state_pct"),
        (3, 0.05, "wrong_state_pct"),
    ],
)
def test_figure_s1_smoke(panel: int, floor: float, metric: str) -> None:
    """Check all markers against the same uncertainty sweep at both tolerances."""
    # The older unpaired baseline differs at two resolutions and uses a different time grid.
    figure = comparison._comparison(comparison._paired_errors(comparison.SWEEP))
    axis = figure.axes[panel]
    assert axis.get_yscale() == "log"
    reference, *series = axis.lines
    np.testing.assert_allclose(np.asarray(reference.get_ydata(), dtype=np.float64), 10.0)
    for line, name in zip(series, ("fofo", "dF", "dI"), strict=True):
        expected: list[float] = []
        for resolution in comparison.RESOLUTIONS:
            suffix = "_wide" if resolution == 1.0 else "_eps005"
            source = comparison.SWEEP.with_name(f"{resolution:.1f}{suffix if floor else ''}.json")
            runs = json.loads(source.read_text(encoding="utf-8"))["runs"]
            (value,) = [
                run[metric]
                for run in runs
                if run["input"] == name and np.isclose(run["eps"], floor)
            ]
            expected.append(float(value))
        # The deposited CSV is rounded to four significant figures.
        plotted = np.asarray(line.get_ydata(), dtype=np.float64)
        np.testing.assert_allclose(plotted, expected, rtol=5e-4)
