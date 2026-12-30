"""settings for the reversible transient absorption example"""

from __future__ import annotations

from pathlib import Path
from typing import Final

FIGURES: Final = Path(__file__).resolve().parents[2] / "figures"
TABLES: Final = FIGURES / "csv"

STATES: Final = ("A", "B", "C")
RANK: Final = len(STATES)
SEED: Final = 0
STARTS: Final = 24
MAX_ITERATIONS: Final = 4000
HISTORY_SIZE: Final = 15
GRADIENT_TOLERANCE: Final = 1e-8
PROJECTED_GRADIENT_LIMIT: Final = 1e-5

STATE_COLOURS: Final = ("#CB3028", "#EC7C1C", "#388CC0")
DECAY_COLOURS: Final = ("#181818", "#D82061", "#008C86")
FIGURE_INCHES: Final = (6.7, 6.65)

DISPLAYED_VALUES: Final = 12
WAVELENGTH_TICKS: Final = tuple(range(400, 701, 50))
DELAY_TICKS: Final = (0.01, 0.1, 1, 10, 100, 1000)
