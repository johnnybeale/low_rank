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
    failed_fits = 0
    for name, resolution in product(plots.INPUTS, plots.RESOLUTIONS):
        data = plots._read_runs(name, resolution)
        transitions = plots._recovered_transitions(data)
        matches = np.all(transitions == simulated_chain, axis=(1, 2))
        assert matches.shape == (10,)
        if not matches.all():
            exceptions[name, resolution] = int(matches.sum())
        # The positive but very slow final two rates in one fit do not count as a failure.
        failed_fits += int(np.any(data["K"][:, simulated_chain] <= 0, axis=1).sum())

    assert exceptions == {("dI", 1.0): 7, ("dI", 2.5): 8, ("dI", 3.0): 7}
    assert plots.SELECTED == (*exceptions, ("qfofo", 3.0))
    assert failed_fits == 7
