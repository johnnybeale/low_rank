"""checks for pairing, reporting and display of the Wilson sensitivity experiment"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pdb_modelling.wilson_kinetics.summarise import (
    Condition,
    IncompleteComparisonError,
    _contrasts,
    _explorer,
    load_groups,
)


def test_pairing_by_seed(tmp_path: Path) -> None:
    # The median of paired differences is generally different from the difference of medians.
    header = (
        "model,occupancy_pct,resolution,seed,input,donor,step_error_pct,decay_error_pct,"
        "population_error_pct,status,exact_chain,weighting_q_error_pct"
    )
    before = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    after = np.array([2, 3, 4, 5, 6, 7, 1, 2, 3, 4])
    rows = [header]
    for model, errors in (("original", before), ("uniform", after)):
        for seed in range(10) if model == "original" else reversed(range(10)):
            rows.append(f"{model},30,2.5,{seed},fofo,TEMP,{errors[seed]},,,ok,1,")
        rows.append(f"{model},30,2.5,-1,fofo,,0,,,ok,1,")
    source = tmp_path / "scores.csv"
    source.write_text("\n".join(rows), encoding="utf-8")
    differences = _contrasts(load_groups(source))
    assert len(differences) == 1
    contrast = differences[0]
    assert contrast["lower"] == 4
    assert contrast["higher"] == 6
    np.testing.assert_allclose(
        float(contrast["median_paired_change_pp"]), np.median(after - before)
    )
    source.write_text("\n".join(rows[:-2]), encoding="utf-8")
    with pytest.raises(IncompleteComparisonError, match="seed set"):
        load_groups(source)


def test_weight_control() -> None:
    # The separate historical map comparison has its own matched q baseline.
    groups = {
        Condition("original", 30, 1.0, "invsigma", "step_error_pct"): np.ones(10),
        Condition("original", 30, 1.0, "invsigma", "weighting_q_error_pct"): np.full(10, 2.0),
    }
    contrast = _contrasts(groups)[0]
    np.testing.assert_allclose(float(contrast["median_paired_change_pp"]), -1)
    assert contrast["lower"] == 10
    html = _explorer(groups)
    assert "__DATA__" not in html
    assert "weighting_q_error_pct" in html
