"""checks for donor pairing and the three-day beamtime budget"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from pdb_modelling.wilson_design import beam
from pdb_modelling.wilson_kinetics.run import _Quadrature, sweep


@pytest.mark.parametrize(("delays", "patterns"), [(10, 129600), (20, 64800), (30, 43200)])
def test_time_budget(delays: int, patterns: int) -> None:
    # The entire pooled dark keeps its precision as more light delays are added.
    np.testing.assert_allclose(beam.HALF_PATTERNS, patterns * delays)
    np.testing.assert_allclose(beam._light_scale(delays), 3.8 * np.sqrt(16000 / patterns))
    np.testing.assert_allclose(
        beam._light_scale(delays) / np.sqrt(delays), beam.guide.k_of(beam.HALF_PATTERNS)
    )


def test_beam_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare against the original noise-only experiment with independent dark data."""
    if "WILSON_QUADRATURE" in os.environ:
        quadrature = _Quadrature(Path(os.environ["WILSON_QUADRATURE"]))
        monkeypatch.setattr(sweep.em, "french_wilson", quadrature)
    # The historical wrapper overwrote the simulation fraction, but the default
    # 30% value still leaked into the metadata if the two differed.
    path = tmp_path / "d30_b20_n10" / "qfofo_3.0_2.npz"
    beam._run(tmp_path, 3.0, 10, 20, 2)
    inputs = dict(n_delays=2, f=0.2, dmin=3.0, noise="donor", b_model="uniform")
    k_light = 3.8 * np.sqrt(16000 / 129600)
    k_dark = 3.8 * np.sqrt(16000 / 1296000)
    pooled = sweep.simulate_data(dict(inputs, noise_scale=k_dark), 2)
    single = sweep.simulate_data(dict(inputs, noise_scale=k_light), 2)
    independent = sweep.simulate_data(dict(inputs, noise_scale=k_light), 3002)
    with np.load(path, allow_pickle=False) as data:
        assert not bool(data["failed"])
        assert str(data["donor"]) == independent["extra"]["donor"] == pooled["extra"]["donor"]
        assert str(data["b_model"]) == "uniform"
        assert int(data["seed"]) == 2
        assert int(data["n_delays"]) == 10
        np.testing.assert_allclose([data["b"], data["occupancy"]], [0.2, 0.2])
        np.testing.assert_allclose([data["k_light"], data["k_dark"]], [k_light, k_dark])
        np.testing.assert_allclose(data["t"], np.logspace(-10, -1, 10), atol=0)
        np.testing.assert_allclose(data["riso_dd"], beam._riso(single["Fd_obs"], single["Fd_obs2"]))
        # The baseline compares different precisions with independent noise draws.
        np.testing.assert_allclose(
            data["riso_base"], beam._riso(independent["Fd_obs"], pooled["Fd_obs"])
        )
        assert np.isfinite(data["riso_ld"]) and data["riso_ld"] > 0
        assert data["K"].shape == (6, 6)
        assert data["P"].shape == (6, 10)
    modified = path.stat().st_mtime_ns
    beam._run(tmp_path, 3.0, 10, 20, 2)
    assert path.stat().st_mtime_ns == modified
