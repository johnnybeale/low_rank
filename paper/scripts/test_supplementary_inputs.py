"""check the selection of kinetic fits in figure S2"""

from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING

import numpy as np

from paper.scripts import supplementary_inputs as plots

if TYPE_CHECKING:
    from pathlib import Path


def test_supplementary_figures_smoke(tmp_path: Path) -> None:
    """Render the manuscript selection and the complete archive separately."""
    plots._write_figures(tmp_path)
    for name in ("sup-selected.pdf", "sup-inputs.pdf"):
        assert (tmp_path / name).read_bytes().startswith(b"%PDF-")


def test_selected_fits() -> None:
    """Check the figure rows and reported chain counts against all 300 noisy fits."""
    simulated_chain = np.eye(len(plots.STATES), k=-1, dtype=bool)
    exceptions: dict[plots.Condition, int] = {}
    fits_with_missing_steps = 0
    below_threshold: dict[plots.Condition, int] = {}
    for name, resolution in product(plots.INPUTS, plots.RESOLUTIONS):
        data = plots._read_runs(name, resolution)
        transitions = plots._recovered_transitions(data)
        matches = np.all(transitions == simulated_chain, axis=(1, 2))
        assert matches.shape == (10,)
        if not matches.all():
            exceptions[name, resolution] = int(matches.sum())
        # Positive rates below the threshold appear in panel (b) but not in panel (c).
        rates = data["K"][:, simulated_chain]
        fits_with_missing_steps += int(np.any(rates <= 0, axis=1).sum())
        slow = (rates > 0) & ~transitions[:, simulated_chain]
        if np.any(slow[:, -2:].all(axis=1)):
            below_threshold[name, resolution] = int(slow[:, -2:].all(axis=1).sum())

    assert exceptions == {("dI", 2.5): 8, ("dI", 3.0): 8}
    assert plots.SELECTED == (("dI", 1.0), *exceptions, ("qfofo", 3.0))
    assert fits_with_missing_steps == 4
    assert below_threshold == {("dI", 2.5): 2}
