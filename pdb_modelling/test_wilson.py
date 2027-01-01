"""regressions for the CarH diffraction models before kinetic analysis"""

from __future__ import annotations

import csv
import json
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import gemmi
import numpy as np
import pytest

from pdb_modelling.wilson import (
    BFactorError,
    BModel,
    Calibration,
    atomic_b,
    calibration,
)
from pdb_modelling.wilson.fit import (
    DarkModel,
    Reflections,
    donor_reflections,
    fit_window,
)
from pdb_modelling.wilson.settings import (
    BANDS,
    MAX_DIRECT_ERROR,
    MAX_SLOPE_RESIDUAL,
    OUTPUT_DIR,
    ROOT,
    STATE_SET,
)

sweep = import_module("pdb_modelling.sweep")


@pytest.fixture
def dark() -> gemmi.Structure:
    """Return a fresh cleaned dark model for each test."""
    structure = gemmi.read_structure(str(ROOT / STATE_SET / "dark.cif"))
    structure.setup_entities()
    return structure


@pytest.mark.parametrize("model", list(BModel))
@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf])
def test_invalid_b(dark: gemmi.Structure, model: BModel, value: float) -> None:
    # Neither replacing nor scaling a B should conceal an invalid input.
    with pytest.raises(BFactorError, match="finite positive"):
        Calibration(model=model, resolution=1.0, value=value)
    dark[0][0][0][0].b_iso = value
    with pytest.raises(BFactorError, match="positive isotropic"):
        calibration(1.0, model=model).apply(dark)


def test_anisotropic_override(dark: gemmi.Structure) -> None:
    # An anisotropic record can take precedence over b_iso in the calculation.
    dark[0][0][0][0].aniso.u11 = 0.1
    with pytest.raises(BFactorError, match="isotropic"):
        calibration(1.5).apply(dark)


@pytest.mark.parametrize("model", list(BModel))
def test_one_parameter_per_series(model: BModel) -> None:
    # Recentring B values separately per state creates artificial differences.
    treatment = calibration(1.0, model=model)
    for state in sweep.pop.STATES:
        original = gemmi.read_structure(str(ROOT / STATE_SET / f"{state}.cif"))
        native = atomic_b(original)
        copy = treatment.apply(original)
        expected = treatment.value if model is BModel.UNIFORM else native * treatment.value
        np.testing.assert_allclose(atomic_b(copy), expected, rtol=1e-7)
        np.testing.assert_array_equal(atomic_b(original), native)
        assert copy is not original


def test_missing_or_duplicate_calibration(tmp_path: Path) -> None:
    """Disallow silent fallback, interpolation and ambiguous tables."""
    with pytest.raises(BFactorError, match="found 0"):
        calibration(1.01)
    table = tmp_path / "table.csv"
    table.write_text("resolution,uniform_b\n1.0,5\n1.0,7\n", encoding="utf-8")
    with pytest.raises(BFactorError, match="found 2"):
        calibration(1.0, table=table)


def test_relative_slope_and_negative_intensities() -> None:
    # Dropping negative observations would change the slope in this example.
    edges = np.linspace(0.1, 0.5, 5)
    centres = (edges[1:] + edges[:-1]) / 2
    # A held-out reflection beyond the fit keeps the common support at the requested limit.
    spacing = np.append(np.repeat(centres**-0.5, 2), 1.0)
    epsilon = np.append(np.tile([1.0, 2.0], 4), 1.0)

    def sample(slope_b: float, scale: float) -> Reflections:
        means = scale * np.exp(-slope_b * centres / 2)
        negatives = -np.arange(1, 5) * means
        pairs = np.column_stack((negatives, 2 * means - negatives))
        intensity = np.append(pairs.ravel(), 1000.0) * epsilon
        return Reflections(spacing, intensity, epsilon)

    donors = (sample(11, 20), sample(8, 1), sample(12, 8))
    window = fit_window(donors, high=0.5**-0.5, low=0.1**-0.5, bins=4)
    np.testing.assert_allclose(window.target, 11.0)
    np.testing.assert_allclose(window.residual(sample(13, 1)), 2.0)
    np.testing.assert_allclose(window.edges, edges)


@pytest.mark.parametrize("intensities", [[1.0, -1.0], [1.0, 0.0]])
def test_unusable_shells(intensities: list[float]) -> None:
    """Never discard a shell that cannot enter the logarithmic fit."""
    sample = Reflections(np.array([3.0, 2.0]), np.asarray(intensities), np.ones(2))
    for edges in (np.array([0.1, 0.2, 0.3]), np.array([0.1, 0.15, 0.2, 0.3])):
        with pytest.raises(BFactorError, match="empty shell or a non-positive"):
            sample.log_profile(edges)


def test_diffraction_model_smoke(dark: gemmi.Structure) -> None:
    # The old resolution-only cache could return the wrong scattering model.
    resolution = 3.0
    uniform, metadata = sweep.diffraction_model(resolution, noise="donor")
    control, info = sweep.diffraction_model(resolution, noise="donor", b_model="proportional")
    native, empty = sweep.diffraction_model(resolution, noise=False)
    assert empty == {}
    assert metadata["b_model"] == "uniform"
    assert info["b_model"] == "proportional"
    assert native is sweep.state_sf(resolution)
    assert uniform is sweep.diffraction_model(resolution, noise=False, b_model="uniform")[0]
    assert not uniform[0].flags.writeable and not uniform[1].flags.writeable
    assert not np.allclose(uniform[1], control[1])
    assert not np.allclose(native[1], control[1])
    for model, result in ((BModel.UNIFORM, uniform), (BModel.PROPORTIONAL, control)):
        donors = tuple(donor_reflections(code) for code in sweep.em.donors_for(resolution))
        window = fit_window(donors, high=BANDS[resolution][0])
        source = DarkModel.prepare(dark, resolution=resolution)
        fitted = source.fit(window, model=model)
        np.testing.assert_allclose(
            fitted.value, calibration(resolution, model=model).value, rtol=1e-5
        )
        np.testing.assert_allclose(
            np.abs(result[1][0]) ** 2, source.predict(fitted).intensity, rtol=1e-5
        )
    with pytest.raises(BFactorError, match="cannot be mixed"):
        sweep.diffraction_model(3.0, noise=True, b_model="uniform")


def test_unsafe_legacy_shift() -> None:
    # The previous additive correction makes some effective atomic Bs negative.
    with pytest.raises(BFactorError, match="minimum B"):
        sweep.em.setup_resolution(None, None, None, 1.5, sweep.em.load_cal())


@pytest.mark.parametrize("model", list(BModel))
@pytest.mark.parametrize("seed", [-1, 0])
def test_grid_and_input_selection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model: BModel, seed: int
) -> None:
    # A previous grid can otherwise cause a complete run to be skipped on resume.
    monkeypatch.setenv("CARH_B_MODEL", model.value)
    monkeypatch.setenv("GRID_OUT", str(tmp_path / "grid"))
    monkeypatch.setenv("INPUTS_OUT", str(tmp_path / "inputs"))
    for name in ("inputs_check", "grid_check"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    grid = import_module("grid_check")
    inputs = grid.ic
    assert Path(grid.OUT) == tmp_path / "grid" / model.value
    assert Path(inputs.OUT) == tmp_path / "inputs" / model.value
    # Exercise output and resumption logic without simulating any kinetics.
    parameter = calibration(3.0, model=model).value
    metadata = {"b_model": model.value, "b_parameter": parameter}
    simulation = Mock(return_value={"hkl": [1], "extra": {**metadata, "noise_scale": 1.0}})
    monkeypatch.setattr(import_module("sweep"), "simulate_data", simulation)
    monkeypatch.setattr(inputs, "analyse_inputs", Mock())
    monkeypatch.setattr(inputs, "data_quality", Mock(return_value={"riso_signal": 0.0}))
    point = dict(grid.BASE, d=3.0)
    grid.run_seed(point, seed)
    inputs.task(3.0, seed)
    assert simulation.call_count == 2
    for call in simulation.call_args_list:
        assert call.args[0]["b_model"] == model.value
        assert call.args[0]["noise"] == ("donor" if seed >= 0 else False)
    records = list(tmp_path.rglob("*.json"))
    assert len(records) == 2
    for path in records:
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["b_model"] == model.value
        np.testing.assert_allclose(result["b_parameter"], parameter)


def test_archived_validation_coverage() -> None:
    """Require validation of all six states for both models at all five limits."""
    with (OUTPUT_DIR / "states.csv").open(encoding="utf-8") as stream:
        states = list(csv.DictReader(stream))
    expected = {
        (d, model.value, state) for d in BANDS for model in BModel for state in sweep.pop.STATES
    }
    assert len(states) == len(expected)
    assert {(float(r["resolution"]), r["model"], r["state"]) for r in states} == expected
    for row in states:
        assert float(row["minimum_b"]) > 0 and float(row["solvent_b"]) > 0
        assert float(row["relative_direct_error"]) < MAX_DIRECT_ERROR
    with (OUTPUT_DIR / "fits.csv").open(encoding="utf-8") as stream:
        fits = list(csv.DictReader(stream))
    for row in fits:
        assert abs(float(row["residual_b"])) < MAX_SLOPE_RESIDUAL
