"""shared design for the paired resolution series"""

from __future__ import annotations

from typing import Final

MAIN: Final = 30  # Occupancy in per cent for the six-input CKD comparison.
OCCUPANCIES: Final = (5, 10, 15, 20, 50)  # Additional points in Figure 4a.
SEEDS: Final = tuple(range(10))
NOISELESS: Final = -1
DELAYS: Final = 28
STATES: Final = 6
PERCENT: Final = 100.0
WEIGHT_LIMITS: Final = (1.0, 1.5)  # Resolution limits in Å for 1/sigma maps.
