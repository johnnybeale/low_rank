"""conditions for the delay and uncertainty series"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from ..wilson_kinetics.settings import DELAYS

HERE: Final = Path(__file__).resolve().parent
GRID: Final = HERE / "grid"
DELAY_COUNTS: Final = (6, 8, 10, 14, 20, DELAYS, 40)
NOISE_FACTORS: Final = (1, 2, 3, 4, 6, 8)
CONDITIONS: Final = (
    *((n, 1) for n in DELAY_COUNTS),
    *((DELAYS, k) for k in NOISE_FACTORS if k > 1),
)
TIME_RANGE: Final = (-10, -1)  # Log10 delay in seconds
INPUTS: Final = ("qfofo", "dF_sigma")
